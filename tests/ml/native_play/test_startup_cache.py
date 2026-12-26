"""The R-inv result cache: a hit re-checks the device, any changed input is a miss (K1 round 2)."""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import host as host_module
from areneon_ml.native_play import queries, rinv, setup
from areneon_ml.native_play import startup_cache as sc
from areneon_ml.native_play import wave_host as wh
from areneon_ml.native_play.buckets import make_buckets
from areneon_ml.native_play.fake_host import PoolQuerySource
from areneon_ml.native_play.host import NativeDriver

from tests.ml.model.support import game
from tests.ml.native_play import test_wave_host as twh
from tests.ml.native_play.support import inference, networks, pool

CPU = torch.device("cpu")
REPORT = rinv.RinvReport(queries=20, distinct=3, replays=4, digests={"d" * 64: "e" * 64})
PASSED = fp.r_inv_entry(True, 20, REPORT.sha256())


def key(**changes: Any) -> str:
    base = fp.fingerprint("b" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    args: dict[str, Any] = {
        "base": base,
        "runtime": sc.runtime_inputs(CPU),
        "game": game(),
        "fillers": setup.fillers(networks(), game()),
        "pool_identity": "pool",
        "checks": 20,
        "seed": 1,
    }
    args.update(changes)
    return sc.rinv_key(**args)


def cross(**changes: Any) -> str:
    args: dict[str, Any] = {
        "base": fp.fingerprint("b" * 64, fp.r_inv_entry(False, 0, "0" * 64)),
        "runtime": sc.runtime_inputs(CPU),
        "game": game(),
        "fillers": setup.fillers(networks(), game()),
        "pool_identity": "pool",
        "buckets": make_buckets((16, 32), 4),
        "checks": 200,
        "graph_checks": {"battle": 25, "preview": 12},
        "seed": 1,
    }
    args.update(changes)
    return sc.cross_key(**args)


def test_the_cross_key_is_stable_and_never_an_rinv_key() -> None:
    assert cross() == cross()
    assert cross(checks=20) != key(checks=20)


def test_the_cross_key_covers_each_input() -> None:
    changed = {
        cross(checks=201),
        cross(graph_checks={"battle": 25, "preview": 13}),
        cross(seed=2),
        cross(pool_identity="other"),
        cross(buckets=make_buckets((16, 32), 8)),
        cross(buckets=make_buckets((16, 64), 4)),
        cross(base=fp.fingerprint("c" * 64, fp.r_inv_entry(False, 0, "0" * 64))),
    }
    assert cross() not in changed
    assert len(changed) == 7


def test_the_keys_take_no_weights() -> None:
    import inspect  # noqa: PLC0415

    for function in (sc.rinv_key, sc.cross_key):
        assert "networks" not in inspect.signature(function).parameters


def other() -> dict[str, Any]:
    nets = {role: copy.deepcopy(net) for role, net in networks().items()}
    with torch.no_grad():
        next(iter(nets["battle"].parameters())).add_(1.0)
    return nets


def test_a_cross_pass_is_found_only_under_its_key(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    assert not cache.lookup_cross(cross())
    cache.store_cross(cross(), 200)
    assert cache.lookup_cross(cross())
    assert not cache.lookup_cross(cross(seed=2))
    assert not cache.lookup_cross(key())  # an R-inv key is another file
    assert (cache.directory / f"cross-{cross()}.json").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "[]",
        '{"format": "cross-cache/2"}',
        '{"format": "x", "key": "K", "checks": 200, "passed": true}',
        '{"format": "cross-cache/2", "key": "other", "checks": 200, "passed": true}',
        '{"format": "cross-cache/2", "key": "K", "checks": 200, "passed": false}',
        '{"format": "cross-cache/2", "key": "K", "checks": 0, "passed": true}',
        '{"format": "cross-cache/2", "key": "K", "checks": true, "passed": true}',
    ],
)
def test_a_damaged_or_failed_cross_entry_is_a_miss(tmp_path: Path, body: str) -> None:
    cache = make_cache(tmp_path)
    (cache.directory / f"cross-{cross()}.json").write_text(
        body.replace("K", cross()), encoding="utf-8"
    )
    assert not cache.lookup_cross(cross())


def test_a_cross_store_refuses_no_checks_and_untrusted_directories(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        cache.store_cross(cross(), 0)
    cache.directory.chmod(0o777)
    cache.store_cross(cross(), 200)
    assert not list(cache.directory.glob("cross-*"))
    assert not cache.lookup_cross(cross())


def test_a_cross_write_that_fails_is_noted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    notes: list[str] = []
    cache = make_cache(tmp_path, notes)

    def broken(*_: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    cache.store_cross(cross(), 200)
    assert list(cache.directory.iterdir()) == []
    assert notes == ["the cross-worker cache entry cannot be written: not stored"]


def test_the_key_is_stable_for_the_same_inputs() -> None:
    assert key() == key()


def test_the_key_covers_checks_seed_and_pool() -> None:
    assert len({key(), key(checks=21), key(seed=2), key(pool_identity="other")}) == 4


def test_the_key_covers_the_environment_fingerprint() -> None:
    other = fp.fingerprint("c" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    assert key(base=other) != key()
    changed = copy.deepcopy(other)
    changed["torch_version"] = "0.0.0"
    assert key(base=changed) != key(base=other)


def test_the_key_ignores_only_the_r_inv_entry_of_the_fingerprint() -> None:
    a = fp.fingerprint("b" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    b = fp.fingerprint("b" * 64, PASSED)
    assert key(base=a) == key(base=b)


def test_the_key_covers_the_graph_configuration() -> None:
    changed = fp.fingerprint("c" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    assert changed["graph_config_hash"] != fp.fingerprint("b" * 64, PASSED)["graph_config_hash"]
    assert key(base=changed) != key()
    assert cross(base=changed) != cross()


def test_the_cache_formats_are_bumped_so_old_entries_are_never_read(tmp_path: Path) -> None:
    assert (sc.CACHE_FORMAT, sc.CROSS_FORMAT) == ("rinv-cache/3", "cross-cache/3")
    cache = make_cache(tmp_path)
    cache.store(key(), PASSED, REPORT.as_dict())
    cache.store_cross(cross(), 200)
    assert cache.lookup(key()) is not None
    assert cache.lookup_cross(cross())
    for path, old in (
        (cache.directory / f"{key()}.json", "rinv-cache/2"),
        (cache.directory / f"cross-{cross()}.json", "cross-cache/1"),
    ):
        current = path.read_text(encoding="utf-8")
        path.write_text(
            current.replace("rinv-cache/3", old).replace("cross-cache/2", old), encoding="utf-8"
        )
    assert cache.lookup(key()) is None
    assert not cache.lookup_cross(cross())


def test_the_key_covers_the_fillers() -> None:
    fillers = setup.fillers(networks(), game())
    fillers["battle"] = pool()[-1]
    assert key(fillers=fillers) != key()


def test_the_key_covers_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    before = key()
    monkeypatch.setattr(sc, "code_digest", lambda: "changed")
    assert key() != before


def test_the_code_digest_covers_the_whole_package_tree() -> None:
    assert len(sc.code_digest()) == 64
    roots = [r.name for r in sc.PACKAGE_ROOTS]
    assert roots == ["areneon_ml", "areneon_contracts"]
    # modules the old hand-kept list missed are under the first root
    ml = sc.PACKAGE_ROOTS[0]
    for name in ("model/sheet.py", "model/candidates.py", "model/features.py", "model/history.py"):
        assert (ml / name).is_file()


def test_a_change_to_any_module_changes_the_tree_digest(tmp_path: Path) -> None:
    tree = tmp_path / "pkg"
    (tree / "model").mkdir(parents=True)
    (tree / "model" / "sheet.py").write_text("A = 1\n", encoding="utf-8")
    (tree / "other.py").write_text("B = 1\n", encoding="utf-8")
    before = sc.tree_digest([tree])
    assert sc.tree_digest([tree]) == before
    (tree / "model" / "sheet.py").write_text("A = 2\n", encoding="utf-8")  # an edit
    edited = sc.tree_digest([tree])
    (tree / "new.py").write_text("", encoding="utf-8")  # an added file
    added = sc.tree_digest([tree])
    (tree / "new.py").rename(tree / "renamed.py")  # a rename
    renamed = sc.tree_digest([tree])
    assert len({before, edited, added, renamed}) == 4


def test_data_files_count_and_bytecode_does_not(tmp_path: Path) -> None:
    tree = tmp_path / "pkg"
    (tree / "reducer" / "data").mkdir(parents=True)
    (tree / "__pycache__").mkdir()
    table = tree / "reducer" / "data" / "stall-moves.json"
    table.write_text("[1]", encoding="utf-8")
    before = sc.tree_digest([tree])
    (tree / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"1")
    (tree / "y.pyc").write_bytes(b"1")
    assert sc.tree_digest([tree]) == before
    table.write_text("[2]", encoding="utf-8")
    assert sc.tree_digest([tree]) != before


def test_the_key_misses_when_a_reducer_data_table_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = sc.PACKAGE_ROOTS[0] / "reducer" / "data"
    assert list(real.glob("*.json")), "the reducer's data tables are under the first root"
    tree = tmp_path / "areneon_ml"
    shutil.copytree(sc.PACKAGE_ROOTS[0], tree, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(sc, "PACKAGE_ROOTS", (tree,))
    before = key()
    target = sorted((tree / "reducer" / "data").glob("*.json"))[0]
    target.write_bytes(target.read_bytes() + b" ")
    assert key() != before


def test_the_key_misses_when_a_module_off_the_old_list_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = tmp_path / "pkg"
    tree.mkdir()
    (tree / "sheet.py").write_text("A = 1\n", encoding="utf-8")
    monkeypatch.setattr(sc, "PACKAGE_ROOTS", (tree,))
    before = key()
    (tree / "sheet.py").write_text("A = 2\n", encoding="utf-8")
    assert key() != before


def test_the_key_covers_the_game_data(monkeypatch: pytest.MonkeyPatch) -> None:
    before = key()
    assert key(game=dataclasses.replace(game(), engine_data_hash="0" * 64)) != before
    other = copy.copy(game())
    monkeypatch.setattr(type(other), "attribute_digest", property(lambda _s: "other"))
    assert key(game=other) != before


# -- the runtime part of the key: each input has a negative control --------------------------------


CHANGES: dict[str, Callable[[pytest.MonkeyPatch], None]] = {
    "cudnn_benchmark": lambda mp: mp.setattr(
        torch.backends.cudnn, "benchmark", not torch.backends.cudnn.benchmark
    ),
    "cudnn_deterministic": lambda mp: mp.setattr(
        torch.backends.cudnn, "deterministic", not torch.backends.cudnn.deterministic
    ),
    "torch_threads": lambda mp: mp.setattr(torch, "get_num_threads", lambda: 99),
    "torch_interop_threads": lambda mp: mp.setattr(torch, "get_num_interop_threads", lambda: 99),
    "python": lambda mp: mp.setattr(sys, "version", "0.0.0 other"),
    "numpy": lambda mp: mp.setattr(sc, "_package_version", lambda _name: "0.0"),
    "torch_cuda": lambda mp: mp.setattr(torch.version, "cuda", "0.0"),
    "torch_git_version": lambda mp: mp.setattr(torch.version, "git_version", "0" * 40),
    "torch_config": lambda mp: mp.setattr(torch.__config__, "show", lambda: "other build"),
    "gpu": lambda mp: mp.setattr(sc, "_gpu_identity", lambda _d: {"uuid": "GPU-other"}),
}


@pytest.mark.parametrize("name", sorted(CHANGES))
def test_the_key_covers_each_runtime_input(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    before = key()
    CHANGES[name](monkeypatch)
    assert key() != before


@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES"])
def test_the_key_covers_the_thread_and_device_variables(name: str) -> None:
    changed = sc.runtime_inputs(CPU, {name: "3"})
    assert key(runtime=changed) != key(runtime=sc.runtime_inputs(CPU, {}))
    assert key(runtime=changed) != key(runtime=sc.runtime_inputs(CPU, {name: "4"}))


def test_the_key_covers_the_deterministic_algorithms_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = key()
    flipped = not torch.are_deterministic_algorithms_enabled()
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: flipped)
    assert key() != before


def test_the_key_covers_the_device_and_its_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "_gpu_identity", lambda _d: None)
    runtimes = [
        sc.runtime_inputs(d)
        for d in (CPU, torch.device("cpu", 0), torch.device("cuda", 0), torch.device("cuda", 1))
    ]
    assert len({key(runtime=r) for r in runtimes}) == 4


# -- the entries: integrity ----------------------------------------------------------------------


def make_cache(tmp_path: Path, log: list[str] | None = None) -> sc.RinvCache:
    directory = tmp_path / "cache"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    notes = [] if log is None else log
    return sc.RinvCache(directory, notes.append)


def stored(cache: sc.RinvCache) -> dict[str, Any]:
    cache.store(key(), PASSED, REPORT.as_dict())
    document: dict[str, Any] = json.loads(
        (cache.directory / f"{key()}.json").read_text(encoding="utf-8")
    )
    return document


def rewrite(cache: sc.RinvCache, document: dict[str, Any]) -> None:
    (cache.directory / f"{key()}.json").write_text(json.dumps(document), encoding="utf-8")


def test_a_stored_result_is_found_and_other_keys_miss(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    cache.store(key(), PASSED, REPORT.as_dict())
    found = cache.lookup(key())
    assert found is not None
    assert (found.r_inv, found.report) == (PASSED, REPORT.as_dict())
    assert cache.lookup(key(seed=2)) is None


def test_a_missing_directory_is_made_by_the_first_store(tmp_path: Path) -> None:
    cache = sc.RinvCache(tmp_path / "new" / "cache")
    assert cache.lookup(key()) is None
    cache.store(key(), PASSED, REPORT.as_dict())
    assert cache.lookup(key()) is not None
    assert (cache.directory.stat().st_mode & 0o022) == 0


def _failed_report(document: dict[str, Any]) -> None:
    document["report"]["mismatch_count"] = 1
    document["r_inv"]["report_sha256"] = sha256_hex(jcs(document["report"]))


TAMPERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "report content": lambda d: d["report"].update(replays=d["report"]["replays"] + 1),
    "report digest": lambda d: d["report"].update(digests={"f" * 64: "f" * 64}),
    "report hash": lambda d: d["r_inv"].update(report_sha256="0" * 64),
    "queries": lambda d: d["r_inv"].update(queries=d["r_inv"]["queries"] + 1),
    "failed report": _failed_report,
    "unhashable report": lambda d: d["report"].update(seed=float("nan")),
    "no report": lambda d: d.update(report=None),
    "a probe field": lambda d: d.update(probe={"a" * 64: "b" * 64}),
    "format": lambda d: d.update(format="other"),
    "key": lambda d: d.update(key="0" * 64),
    "extra": lambda d: d.update(extra=1),
    "failed entry": lambda d: d["r_inv"].update(result="failed"),
}


def tamper(document: dict[str, Any], how: str) -> dict[str, Any]:
    document = copy.deepcopy(document)
    TAMPERS[how](document)
    return document


@pytest.mark.parametrize("how", sorted(TAMPERS))
def test_a_tampered_entry_is_a_miss(tmp_path: Path, how: str) -> None:
    cache = make_cache(tmp_path)
    rewrite(cache, tamper(stored(cache), how))
    assert cache.lookup(key()) is None


@pytest.mark.parametrize("body", ["not json", "[]", "{}"])
def test_an_unreadable_entry_is_a_miss(tmp_path: Path, body: str) -> None:
    cache = make_cache(tmp_path)
    (cache.directory / f"{key()}.json").write_text(body, encoding="utf-8")
    assert cache.lookup(key()) is None


def test_a_failed_or_reportless_result_is_never_stored(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    with pytest.raises(ValueError, match="passed"):
        cache.store(key(), fp.r_inv_entry(False, 20, REPORT.sha256()), REPORT.as_dict())
    with pytest.raises(ValueError, match="report"):
        cache.store(key(), PASSED, {**REPORT.as_dict(), "replays": 9})


def test_a_bad_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="64"):
        make_cache(tmp_path).lookup("../x")


def test_a_group_or_world_writable_directory_is_not_used(tmp_path: Path) -> None:
    notes: list[str] = []
    cache = make_cache(tmp_path, notes)
    cache.store(key(), PASSED, REPORT.as_dict())
    for mode in (0o770, 0o707, 0o777):
        cache.directory.chmod(mode)
        assert cache.lookup(key()) is None
    cache.store(key(seed=2), PASSED, REPORT.as_dict())
    assert not (cache.directory / f"{key(seed=2)}.json").exists()
    cache.record({"kind": "x"})
    assert not (cache.directory / sc.EVIDENCE_FILE).exists()
    assert notes
    assert all("writable by group or others" in n for n in notes[:3])
    assert str(tmp_path) not in " ".join(notes)
    cache.directory.chmod(0o700)
    assert cache.lookup(key()) is not None


def test_a_directory_of_another_owner_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes: list[str] = []
    cache = make_cache(tmp_path, notes)
    cache.store(key(), PASSED, REPORT.as_dict())
    me = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: me + 1)
    assert cache.lookup(key()) is None
    assert any("owned by the current user" in n for n in notes)


def test_a_link_or_a_file_is_not_a_cache_directory(tmp_path: Path) -> None:
    notes: list[str] = []
    real = make_cache(tmp_path)
    real.store(key(), PASSED, REPORT.as_dict())
    link = tmp_path / "link"
    link.symlink_to(real.directory)
    assert sc.RinvCache(link, notes.append).lookup(key()) is None
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    assert sc.RinvCache(file, notes.append).lookup(key()) is None
    assert len(notes) == 2


def test_a_path_under_a_file_is_not_a_cache_directory(tmp_path: Path) -> None:
    notes: list[str] = []
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    assert sc.RinvCache(file / "cache", notes.append).lookup(key()) is None
    assert notes == ["the R-inv cache directory cannot be inspected: not used"]


def test_a_failed_write_is_noted_and_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes: list[str] = []
    cache = make_cache(tmp_path, notes)

    def broken(*_: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    cache.store(key(), PASSED, REPORT.as_dict())
    assert list(cache.directory.iterdir()) == []
    assert notes == ["the R-inv cache entry cannot be written: not stored"]
    assert "disk full" not in notes[0]


def test_a_directory_that_cannot_be_made_is_noted_not_raised(tmp_path: Path) -> None:
    notes: list[str] = []
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    sc.RinvCache(file / "sub", notes.append).store(key(), PASSED, REPORT.as_dict())
    assert notes == ["the R-inv cache directory cannot be inspected: not used"]


def test_the_stored_file_is_private(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    cache.store(key(), PASSED, REPORT.as_dict())
    assert (cache.directory / f"{key()}.json").stat().st_mode & 0o077 == 0


def test_an_unwritable_events_file_is_noted_not_fatal(tmp_path: Path) -> None:
    notes: list[str] = []
    cache = make_cache(tmp_path, notes)
    (cache.directory / sc.EVIDENCE_FILE).mkdir()
    cache.record({"kind": "x"})
    assert notes == ["the R-inv cache events file cannot be written"]


# -- the probe ----------------------------------------------------------------------------------


ROWS = 6


class Invariant:
    """A row-invariant stand-in inference with ``ROWS``-row buckets: each row is its own query's
    single-row answer. ``fault`` may perturb the logits of a replay (a device fault)."""

    def __init__(self, fault: Callable[[Invariant, list[Any], Any], None] | None = None) -> None:
        self.real = inference(rows=1)
        self.buckets = make_buckets((16, 32, 64, 128, 384), ROWS)
        self.fault = fault

    def filler(self, role: str) -> Any:
        return self.real.filler(role)

    def forward_rows(self, role: str, index: int, queries: Any) -> Any:
        parts = [self.real.forward_rows(role, index, [q]) for q in queries]
        logits, value, probabilities = (torch.cat([p[i] for p in parts]) for i in range(3))
        if self.fault is not None:
            self.fault(self, list(queries), logits)
        return logits, value, probabilities


def probe_of(inf: Invariant, seed: int = 1) -> dict[str, str] | None:
    return sc.probe_digests(inf, pool()[:12], seed)


def test_an_invariant_device_passes_the_probe_in_every_mode() -> None:
    first = probe_of(Invariant())
    assert first is not None
    assert first == probe_of(Invariant())
    assert first == probe_of(Invariant(), seed=2)  # the digests are the references: seed-free


def middle_row(inf: Invariant, queries: list[Any], logits: Any) -> None:
    if len(queries) == ROWS and all(q is queries[0] for q in queries):
        logits[ROWS // 2] += 1.0


def partial_only(inf: Invariant, queries: list[Any], logits: Any) -> None:
    if 1 < len(queries) < ROWS:
        logits += 1.0


def alone_only(inf: Invariant, queries: list[Any], logits: Any) -> None:
    filler = inf.filler(queries[-1].kind)
    if len(queries) > 1 and all(q is filler for q in queries[:-1]):
        logits[-1] += 1.0


def full_only(inf: Invariant, queries: list[Any], logits: Any) -> None:
    if len(queries) == ROWS and len({id(q) for q in queries}) > 1:
        logits += 1.0


@pytest.mark.parametrize("fault", [middle_row, partial_only, alone_only, full_only])
def test_a_fault_in_one_row_or_one_mode_makes_a_miss(
    fault: Callable[[Invariant, list[Any], Any], None],
) -> None:
    assert probe_of(Invariant(fault)) is None


def test_the_probe_checks_every_row_of_the_rows_replay() -> None:
    for row in range(ROWS):

        def one_row(inf: Invariant, queries: list[Any], logits: Any, row: int = row) -> None:
            if len(queries) == ROWS and all(q is queries[0] for q in queries):
                logits[row] += 1.0

        assert probe_of(Invariant(one_row)) is None


def test_the_probe_digests_follow_the_weights() -> None:
    other = {role: copy.deepcopy(net) for role, net in networks().items()}
    with torch.no_grad():
        for net in other.values():
            for parameter in net.parameters():
                parameter.add_(0.5)
    changed = Invariant()
    changed.real._networks = {role: net.eval() for role, net in other.items()}
    assert probe_of(changed) != probe_of(Invariant())


def test_the_probe_works_on_one_row_buckets() -> None:
    inf = inference(rows=1)
    queries = pool()[:5]
    first = sc.probe_digests(inf, queries)
    assert first is not None
    assert first == sc.probe_digests(inf, queries)
    assert set(first) == {rinv.query_key(q) for q in queries}


def test_the_default_probe_spans_the_candidate_counts() -> None:
    args = wh.parse_args(["--dex", "d", "--rinv-views", "30"])
    probe = wh.rinv_probe(args, networks(), game())
    again = wh.rinv_probe(args, networks(), game())
    assert [rinv.query_key(q) for q in probe] == [rinv.query_key(q) for q in again]
    for role in ("preview", "battle"):
        mine = [q for q in probe if q.kind == role]
        assert 1 < len(mine) <= sc.PROBE_PER_ROLE
        assert role == "preview" or len({q.pending.shape[0] for q in mine}) > 1


# -- the driver ---------------------------------------------------------------------------------


def test_the_driver_adopts_a_cached_entry_without_running_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))

    def refuse(*_: Any) -> None:
        raise AssertionError("R-inv ran")

    monkeypatch.setattr(rinv, "run_rinv", refuse)
    environment = driver.ensure_environment(tmp_path, [], 20, 1, cached=PASSED)
    assert environment["r_inv"] == PASSED
    assert fp.read_fingerprint(tmp_path / fp.FINGERPRINT_FILE)["r_inv"] == PASSED
    assert driver.report is None


def test_the_driver_keeps_the_report_it_measured(tmp_path: Path) -> None:
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))
    environment = driver.ensure_environment(tmp_path, pool(), 20, 1)
    assert driver.report is not None
    assert driver.report.sha256() == environment["r_inv"]["report_sha256"]


def test_a_failed_rinv_raises_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))
    monkeypatch.setattr(rinv, "run_rinv", lambda *_: rinv.RinvReport(queries=3, mismatch_count=1))
    with pytest.raises(host_module.RinvFailed):
        driver.ensure_environment(tmp_path, pool(), 20, 1)
    assert not (tmp_path / fp.FINGERPRINT_FILE).exists()


def test_a_changed_environment_is_refused_against_the_committed_file(tmp_path: Path) -> None:
    committed = tmp_path / "committed"
    committed.mkdir()
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))
    environment = driver.ensure_environment(committed, pool(), 20, 1)
    other = {**environment, "torch_version": "0.0.0"}
    (committed / fp.FINGERPRINT_FILE).unlink()
    fp.write_fingerprint(committed, other)
    with pytest.raises(host_module.EnvironmentChanged):
        driver.ensure_environment(
            tmp_path, pool(), 20, 1, committed=committed / fp.FINGERPRINT_FILE
        )
    driver.ensure_environment(
        tmp_path, pool(), 20, 1, committed=committed / fp.FINGERPRINT_FILE, accept_change=True
    )


# -- the wave host with a cache ------------------------------------------------------------------


def good_probe() -> list[Any]:
    out: list[Any] = []
    for role in ("preview", "battle"):
        seen: dict[str, Any] = {}
        for q in pool():
            if q.kind == role:
                seen.setdefault(rinv.query_key(q), q)
        out += list(seen.values())[: sc.GATE_MIN_PER_ROLE]
    return out


def cached_ports(calls: list[str], identity: str = "pool") -> wh.Ports:
    base = twh.ports()

    def pool_of(*args: Any) -> Any:
        calls.append("pool")
        return base.pool_of(*args)

    return wh.Ports(
        base.networks_of, pool_of, base.make_port, lambda *_: identity, lambda *_: good_probe()
    )


def counting(ran: list[int], real: Any) -> Any:
    def run(*args: Any) -> Any:
        ran.append(1)
        return real(*args)

    return run


def without_timing(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k != "stages"}


def play(
    tmp_path: Path, env_name: str, ports: wh.Ports, *extra: str
) -> tuple[int, str, str, bytes]:
    env = tmp_path / env_name / "inference-env.json"
    out, err = io.StringIO(), io.StringIO()
    argv = ["--dex", "dex.json", "--rows", "1", "--rinv-checks", "20", *extra]
    text = json.dumps(twh.request(3, env)) + "\n"
    code = wh.run(argv, io.StringIO(text), out, err, ports)
    return code, out.getvalue(), err.getvalue(), env.read_bytes() if env.exists() else b""


def evidence_of(err: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len(wh.EVIDENCE_PREFIX) :])
        for line in err.splitlines()
        if line.startswith(wh.EVIDENCE_PREFIX)
    ]


def cache_args(tmp_path: Path) -> tuple[str, str]:
    directory = tmp_path / "cache"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    return "--rinv-cache", str(directory)


def test_a_second_host_with_the_same_inputs_adopts_the_result_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = cache_args(tmp_path)
    calls: list[str] = []
    first = play(tmp_path, "a", cached_ports(calls), *extra)
    assert first[0] == 0, first[2]
    assert calls == ["pool"]
    real = rinv.run_rinv
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, real))
    second = play(tmp_path, "b", cached_ports(calls), *extra)
    assert second[0] == 0, second[2]
    assert calls == ["pool"], "the pool was encoded again"
    assert ran == [], "R-inv ran on a hit"
    assert [without_timing(e) for e in twh.lines_of(second[1])] == [
        without_timing(e) for e in twh.lines_of(first[1])
    ]
    assert second[3] == first[3]


def test_a_hit_and_a_miss_are_visible_in_the_evidence(tmp_path: Path) -> None:
    extra = cache_args(tmp_path)
    calls: list[str] = []
    first = play(tmp_path, "a", cached_ports(calls), *extra)
    second = play(tmp_path, "b", cached_ports(calls), *extra)
    (miss,), (hit,) = evidence_of(first[2]), evidence_of(second[2])
    assert (miss["outcome"], hit["outcome"]) == ("miss", "hit")
    assert miss["key"] == hit["key"]
    assert len(hit["key"]) == 64
    assert hit["report_sha256"] == miss["report_sha256"]
    assert len(hit["report_sha256"]) == 64
    assert hit["pid"] == miss["pid"] == os.getpid()
    assert hit["probe"]["queries"] > 0
    assert hit["probe"]["passed"] is True
    logged = (Path(extra[1]) / sc.EVIDENCE_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["outcome"] for line in logged] == ["miss", "hit"]
    assert all(json.loads(line)["report_sha256"] == hit["report_sha256"] for line in logged)
    assert all(json.loads(line)["pid"] == os.getpid() for line in logged)
    assert b"cache" not in second[3]
    assert b"probe" not in second[3]


def test_a_row_dependent_device_fails_the_hit_probe_and_runs_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = cache_args(tmp_path)
    calls: list[str] = []
    first = play(tmp_path, "a", cached_ports(calls), *extra)
    monkeypatch.setattr(sc, "gate_probe", lambda *_: None)
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, rinv.run_rinv))
    second = play(tmp_path, "b", cached_ports(calls), *extra)
    assert second[0] == 0, second[2]
    assert ran == [1]
    assert calls == ["pool", "pool"]
    (event,) = evidence_of(second[2])
    assert (event["outcome"], event["reason"]) == ("miss", "probe failed")
    assert event["probe"]["passed"] is False
    assert second[3] == first[3]


def test_a_start_with_other_weights_is_a_hit_and_runs_no_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = cache_args(tmp_path)
    calls: list[str] = []
    ports = cached_ports(calls)
    assert play(tmp_path, "a", ports, *extra)[0] == 0
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, rinv.run_rinv))

    def other_weights(args: Any) -> Any:
        nets, g = ports.networks_of(args)
        for net in nets.values():
            with torch.no_grad():
                for parameter in net.parameters():
                    parameter.add_(0.25)
        return nets, g

    changed = dataclasses.replace(ports, networks_of=other_weights)
    code, _, err, _ = play(tmp_path, "b", changed, *extra)
    assert code == 0, err
    assert ran == []
    assert calls == ["pool"]
    assert evidence_of(err)[0]["outcome"] == "hit"


def test_a_miss_stores_the_result_without_measuring_any_probe_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = cache_args(tmp_path)

    def refuse(*_: Any) -> None:
        raise AssertionError("probe digests were computed")

    monkeypatch.setattr(sc, "probe_digests", refuse)
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), *extra)[0] == 0
    (entry,) = Path(extra[1]).glob("*.json")
    assert "probe" not in json.loads(entry.read_text(encoding="utf-8"))


@pytest.mark.parametrize("probe", [[], "filler"])
def test_a_probe_without_enough_queries_never_makes_a_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Any
) -> None:
    extra = cache_args(tmp_path)
    base = cached_ports([])

    def thin(args: Any, nets: Any, g: Any) -> Any:
        if probe == "filler":
            return [setup.fillers(nets, g)[role] for role in sorted(nets)] * 5
        return []

    ports = dataclasses.replace(base, probe_of=thin)
    assert play(tmp_path, "a", ports, *extra)[0] == 0
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, rinv.run_rinv))
    code, _, err, _ = play(tmp_path, "b", ports, *extra)
    assert code == 0, err
    assert ran == [1]
    (event,) = evidence_of(err)
    assert (event["outcome"], event["reason"]) == ("miss", "probe too small")


@pytest.mark.parametrize(
    ("extra", "identity"),
    [(("--rinv-checks", "21"), "pool"), (("--seed", "2"), "pool"), ((), "other-pool")],
)
def test_a_changed_input_misses_the_cache_and_runs_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple[str, ...], identity: str
) -> None:
    where = cache_args(tmp_path)
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), *where)[0] == 0
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, rinv.run_rinv))
    ports = cached_ports(calls, identity)
    code, _, err, _ = play(tmp_path, "b", ports, *where, *extra)
    assert code == 0, err
    assert ran == [1]
    assert calls == ["pool", "pool"]


def test_a_changed_device_setting_misses_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    where = cache_args(tmp_path)
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), *where)[0] == 0
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    code, _, err, _ = play(tmp_path, "b", cached_ports(calls), *where)
    assert code == 0, err
    assert calls == ["pool", "pool"]


def test_a_tampered_cache_entry_is_measured_again_and_rewritten(tmp_path: Path) -> None:
    where = cache_args(tmp_path)
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), *where)[0] == 0
    (entry,) = Path(where[1]).glob("*.json")
    document = json.loads(entry.read_text(encoding="utf-8"))
    document["report"]["replays"] += 1
    entry.write_text(json.dumps(document), encoding="utf-8")
    assert play(tmp_path, "b", cached_ports(calls), *where)[0] == 0
    assert calls == ["pool", "pool"]
    assert play(tmp_path, "c", cached_ports(calls), *where)[0] == 0
    assert calls == ["pool", "pool"]


def test_a_lax_cache_directory_runs_rinv_in_full_and_says_why(tmp_path: Path) -> None:
    where = cache_args(tmp_path)
    Path(where[1]).chmod(0o777)
    calls: list[str] = []
    results = [play(tmp_path, name, cached_ports(calls), *where) for name in ("a", "b")]
    assert all(r[0] == 0 for r in results)
    assert calls == ["pool", "pool"]
    assert not list(Path(where[1]).glob("*.json"))
    notes = [
        e["note"] for r in results for e in evidence_of(r[2]) if e["kind"] == "rinv_cache_note"
    ]
    assert notes
    assert "writable by group or others" in notes[0]
    assert str(tmp_path) not in " ".join(notes)


def test_without_a_cache_directory_rinv_always_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(sc.CACHE_ENV, raising=False)
    calls: list[str] = []
    for name in ("a", "b"):
        result = play(tmp_path, name, cached_ports(calls))
        assert result[0] == 0
        assert evidence_of(result[2]) == []
    assert calls == ["pool", "pool"]


def test_the_environment_variable_names_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(sc.CACHE_ENV, cache_args(tmp_path)[1])
    calls: list[str] = []
    for name in ("a", "b"):
        assert play(tmp_path, name, cached_ports(calls))[0] == 0
    assert calls == ["pool"]


@pytest.mark.parametrize("missing", ["identity", "probe"])
def test_ports_without_an_identity_or_a_probe_never_use_the_cache(
    tmp_path: Path, missing: str
) -> None:
    calls: list[str] = []
    ports = cached_ports(calls)
    bare = wh.Ports(
        ports.networks_of,
        ports.pool_of,
        ports.make_port,
        None if missing == "identity" else ports.pool_identity,
        None if missing == "probe" else ports.probe_of,
    )
    where = cache_args(tmp_path)
    for name in ("a", "b"):
        assert play(tmp_path, name, bare, *where)[0] == 0
    assert calls == ["pool", "pool"]
    assert not list(Path(where[1]).glob("*"))


def test_the_default_pool_identity_covers_views_seed_and_encoders() -> None:
    args = wh.parse_args(["--dex", "d", "--rinv-views", "5"])
    nets, g = networks(), game()
    base = wh.rinv_pool_identity(args, nets, g)
    assert wh.rinv_pool_identity(args, nets, g) == base
    for other in (["--rinv-views", "6"], ["--rinv-views", "5", "--seed", "2"]):
        assert wh.rinv_pool_identity(wh.parse_args(["--dex", "d", *other]), nets, g) != base


# -- bucket rows sized to the wave ----------------------------------------------------------------


def seen_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, games: int = 5
) -> list[int]:
    # the row counts are under test here, not R-inv (the CPU twin passes it only at one row)
    monkeypatch.setattr(
        rinv, "run_rinv", lambda *_: rinv.RinvReport(queries=1, distinct=1, replays=1)
    )
    found: list[int] = []
    base = twh.fake_port()

    def make(req: wh.WaveRequest, context: wh.PortContext) -> Any:
        found.extend(b.rows for b in context.buckets)
        return base(req, context)

    out, err = io.StringIO(), io.StringIO()
    argv = ["--dex", "dex.json", "--rinv-checks", "20", *extra]
    text = json.dumps(twh.request(games, tmp_path / "inference-env.json")) + "\n"
    ports = twh.ports(make)
    code = wh.run(argv, io.StringIO(text), out, err, ports)
    assert code == 0, err.getvalue()
    return found


def test_rows_auto_is_two_rows_per_slot_of_the_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5 games: 3 slots (the two half-waves share the games), at most 2 seats each: 6 rows
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "auto")) == {6}


def test_rows_auto_follows_the_slot_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "auto", "--slots", "2")) == {4}


def test_a_given_row_count_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "3")) == {3}


def test_the_rows_are_never_more_than_the_default() -> None:
    assert wh.auto_rows(10_000) == 512
    assert wh.auto_rows(1) == 2


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_bad_rows_value_is_refused(value: str) -> None:
    with pytest.raises(SystemExit):
        wh.parse_args(["--dex", "d", "--rows", value])


# -- the reload gate's pieces ------------------------------------------------------------------


def served_rows() -> list[Any]:
    return [q for q in pool() if q.pending.shape[0] <= 384]


def reservoir_of(rows: list[Any], size: int = 3, seed: int = 0) -> sc.Reservoir:
    reservoir = sc.Reservoir(size, seed)
    for row in rows:
        reservoir.offer(row)
    return reservoir


def test_the_reservoir_keeps_the_same_rows_for_any_arrival_order() -> None:
    import random  # noqa: PLC0415

    rows = [q for q in served_rows() if q.kind == "battle"]
    assert len({rinv.query_key(q) for q in rows}) > 3
    want = [rinv.query_key(q) for q in reservoir_of(rows).rows()]
    assert len(want) == 3
    for seed in range(5):
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        assert [rinv.query_key(q) for q in reservoir_of(shuffled).rows()] == want
    assert [rinv.query_key(q) for q in reservoir_of(rows + rows).rows()] == want  # repeats
    by_rank = sorted(rows, key=sc.row_rank)
    assert [rinv.query_key(q) for q in by_rank[:3]] == want  # the k smallest of the ranking
    other = [rinv.query_key(q) for q in reservoir_of(rows, seed=1).rows()]
    assert other != want  # the seed is part of the ranking
    assert len(reservoir_of(rows)) == 3


def test_a_reservoir_keeps_at_least_one_row() -> None:
    with pytest.raises(ValueError, match="at least one"):
        sc.Reservoir(0)


def test_the_gate_plan_probes_every_graph_and_spreads_over_the_candidate_counts() -> None:
    inf = Invariant()
    plan = sc.gate_plan(inf, {}, pool(), ("preview", "battle"))
    assert set(plan) == {(r, i) for r in ("preview", "battle") for i in range(len(inf.buckets))}
    for role in ("preview", "battle"):
        mine = [(i, q) for (r, i), qs in plan.items() if r == role for q in qs]
        real = {rinv.query_key(q) for _, q in mine if q is not inf.filler(role)}
        assert len(real) >= sc.GATE_MIN_PER_ROLE
        assert all(plan[(role, i)][-1] is inf.filler(role) for i in range(len(inf.buckets)))
        for (r, i), qs in plan.items():
            assert r != role or all(q.pending.shape[0] <= inf.buckets[i].max_candidates for q in qs)


def test_the_gate_plan_prefers_served_rows_and_ignores_arrival_order() -> None:
    inf = Invariant()
    rows = [q for q in served_rows() if q.kind == "battle"]
    index = bucket_index_of(inf, rows[0])
    here = [q for q in rows if bucket_index_of(inf, q) == index]
    forward = {("battle", index): reservoir_of(here, sc.RESERVOIR_ROWS)}
    backward = {("battle", index): reservoir_of(here[::-1], sc.RESERVOIR_ROWS)}

    def keys(plan: dict[Any, list[Any]]) -> dict[Any, list[str]]:
        return {k: [rinv.query_key(q) for q in qs] for k, qs in plan.items()}

    plan = sc.gate_plan(inf, forward, [], ("battle",))
    assert keys(plan) == keys(sc.gate_plan(inf, backward, [], ("battle",)))
    served = plan[("battle", index)]
    assert served[-1] is inf.filler("battle")
    assert {rinv.query_key(q) for q in served[:-1]} <= {rinv.query_key(q) for q in here}
    assert len(served) == sc.GATE_PER_BUCKET + 1 or len(here) < sc.GATE_PER_BUCKET


def bucket_index_of(inf: Invariant, query: Any) -> int:
    from areneon_ml.native_play.buckets import bucket_index  # noqa: PLC0415

    return bucket_index(int(query.pending.shape[0]), inf.buckets)


def test_the_gate_probe_passes_an_invariant_device_and_names_each_graph() -> None:
    inf = Invariant()
    plan = sc.gate_plan(inf, {}, pool(), ("preview", "battle"))
    found = sc.gate_probe(inf, plan, 5)
    assert found is not None
    assert found == sc.gate_probe(inf, plan, 5)
    assert {k.split(":")[:2] and tuple(k.split(":")[:2]) for k in found} == {
        (r, str(i)) for (r, i) in plan
    }


@pytest.mark.parametrize("fault", [middle_row, partial_only, alone_only, full_only])
def test_the_gate_probe_catches_a_row_dependent_device(
    fault: Callable[[Invariant, list[Any], Any], None],
) -> None:
    inf = Invariant(fault)
    assert sc.gate_probe(inf, sc.gate_plan(inf, {}, pool(), ("battle",)), 5) is None


def test_a_non_finite_answer_fails_the_probe() -> None:
    def poison(inf: Invariant, queries: list[Any], logits: Any) -> None:
        logits += float("nan")

    inf = Invariant(poison)
    assert sc.gate_probe(inf, sc.gate_plan(inf, {}, pool(), ("battle",)), 5) is None
    assert probe_of(Invariant(poison)) is None


def test_a_kept_row_owns_its_tensors() -> None:
    row = copy.deepcopy(served_rows()[0])
    reservoir = sc.Reservoir(2)
    reservoir.offer(row)
    key = rinv.query_key(reservoir.rows()[0])
    row.pending.zero_()  # a ring section's memory is overwritten by the next half-wave
    row.mon_cat.fill_(7)
    assert rinv.query_key(reservoir.rows()[0]) == key


def test_a_top_up_spreads_over_the_candidate_counts() -> None:
    inf = Invariant()
    plan = sc.gate_plan(inf, {}, pool(), ("preview", "battle"))
    for role in ("preview", "battle"):
        wanted = len({q.pending.shape[0] for q in pool() if q.kind == role})
        mine = {
            int(q.pending.shape[0])
            for (r, _), qs in plan.items()
            if r == role
            for q in qs
            if q is not inf.filler(role)
        }
        assert len(mine) >= min(3, wanted)
        assert wanted >= 3 or role == "preview"  # the battle pool has the spread


def test_a_row_above_the_threshold_costs_no_full_key_and_no_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [q for q in served_rows() if q.kind == "battle"]
    reservoir = reservoir_of(rows)
    calls: list[int] = []
    real = rinv.query_key

    def counted(query: Any) -> str:
        calls.append(1)
        return real(query)

    monkeypatch.setattr(rinv, "query_key", counted)
    best = max(sc.cheap_rank(k, 0) for k in reservoir.rows())
    worse = [q for q in rows if sc.cheap_rank(q, 0) > best]
    assert worse
    for row in worse:
        reservoir.offer(row)
    assert calls == []  # only the cheap rank was computed
    assert [real(q) for q in reservoir.rows()] == [real(q) for q in reservoir_of(rows).rows()]


def test_a_kept_row_is_a_copy_of_every_field() -> None:
    row = served_rows()[0]
    owned = sc._owned(row)
    assert (owned.kind, owned.n_own) == (row.kind, row.n_own)
    for name, tensor in row.tensors().items():
        assert owned.tensors()[name].data_ptr() != tensor.data_ptr()
        assert torch.equal(owned.tensors()[name], tensor)


def test_rows_of_equal_cheap_rank_are_ordered_by_content_for_any_arrival(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import random  # noqa: PLC0415

    monkeypatch.setattr(sc, "cheap_rank", lambda query, seed=0: 5)
    rows = [q for q in served_rows() if q.kind == "battle"]
    want = sorted(rinv.query_key(q) for q in rows)[:3]
    for seed in range(4):
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        got = [rinv.query_key(q) for q in reservoir_of(shuffled).rows()]
        assert got == want


def test_the_rank_is_one_hash_of_one_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib  # noqa: PLC0415

    row = served_rows()[0]
    seen: list[type] = []
    real = hashlib.blake2b

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(type(args[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(hashlib, "blake2b", spy)
    assert sc.cheap_rank(row, 0) == sc.cheap_rank(row, 0)
    assert len(seen) == 2  # one hash call per rank, none per tensor
    assert sc.cheap_rank(row, 0) != sc.cheap_rank(row, 1)


def test_a_row_that_is_not_contiguous_ranks_like_its_contiguous_copy() -> None:
    row = served_rows()[0]
    spread = dataclasses.replace(row, mon_cat=row.mon_cat.t().contiguous().t())
    assert not spread.mon_cat.is_contiguous()
    assert sc.cheap_rank(spread, 3) == sc.cheap_rank(row, 3)


# -- the encoded R-inv pool, kept beside the results ----------------------------------------------


def same_queries(a: list[Any], b: list[Any]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        tx, ty = x.tensors(), y.tensors()
        if (x.kind, x.n_own, sorted(tx)) != (y.kind, y.n_own, sorted(ty)):
            return False
        for name, tensor in tx.items():
            other = ty[name]
            if tensor.dtype != other.dtype or tensor.shape != other.shape:
                return False
            if not torch.equal(tensor, other):
                return False
    return True


def test_the_pool_key_covers_the_identity_the_code_and_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = sc.pool_key("pool")
    assert sc.KEY_PATTERN.fullmatch(base)
    assert sc.pool_key("pool") == base
    assert sc.pool_key("other") != base
    monkeypatch.setattr(sc, "code_digest", lambda: "f" * 64)
    assert sc.pool_key("pool") != base
    code = sc.pool_key("pool")
    monkeypatch.setattr(torch, "__version__", "0.0.0")
    assert sc.pool_key("pool") != code


def test_a_stored_pool_reads_back_exactly_and_only_the_newest_is_kept(tmp_path: Path) -> None:
    store = sc.RinvCache(tmp_path / "cache")
    first, second = "1" * 64, "2" * 64
    assert store.lookup_pool(first) is None
    store.store_pool(first, pool())
    found = store.lookup_pool(first)
    assert found is not None
    assert same_queries(found, pool())
    store.store_pool(second, pool()[:3])
    assert store.lookup_pool(first) is None
    assert same_queries(store.lookup_pool(second) or [], pool()[:3])
    assert sorted(p.name for p in (tmp_path / "cache").glob("pool-*")) == [
        f"pool-{second}.safetensors"
    ]
    with pytest.raises(ValueError, match="64 lower-case hex"):
        store.lookup_pool("nope")
    with pytest.raises(ValueError, match="64 lower-case hex"):
        store.store_pool("nope", [])


def write_pool(
    path: Path, document: object, tensors: dict[str, torch.Tensor], metadata: object = None
) -> None:
    """A pool file in the stored layout, with whatever document and tensors a case needs."""
    meta = {sc.POOL_METADATA: json.dumps(document)} if metadata is None else metadata
    path.write_bytes(sc._pack_tensors(tensors, meta))  # type: ignore[arg-type]


def test_the_stored_pool_keeps_every_dtype_shape_and_optional_row(tmp_path: Path) -> None:
    store = sc.RinvCache(tmp_path)
    k = "7" * 64
    base = pool()[0]
    n = int(base.pending.shape[0])
    # the optional rows of the probe options, one query with three threat rows and none of the foes
    rich = dataclasses.replace(
        base,
        cand_num=torch.rand(n, 3, 2),
        thr_idx=torch.arange(9).reshape(3, 3),
        thr_cat=torch.arange(6).reshape(3, 2),
        thr_num=torch.rand(3, 4),
        foe_idx=torch.zeros(0, 1, dtype=torch.int64),
        foe_cat=torch.zeros(0, 2, dtype=torch.int64),
        foe_num=torch.zeros(0, 3),
    )
    stored = [*pool(), rich]
    store.store_pool(k, stored)
    found = store.lookup_pool(k) or []
    assert same_queries(found, stored)
    dtypes = {t.dtype for q in found for t in q.tensors().values()}
    assert dtypes == {torch.int64, torch.float32}
    assert found[-1].foe_num is not None
    assert found[-1].foe_num.shape == (0, 3)
    assert all(
        sorted(a.tensors()) == sorted(b.tensors()) for a, b in zip(found, stored, strict=True)
    )


def test_a_pool_file_that_is_not_exactly_a_pool_is_not_used(tmp_path: Path) -> None:
    store = sc.RinvCache(tmp_path)
    k = "3" * 64
    path = tmp_path / f"pool-{k}.safetensors"
    path.write_bytes(b"not a safetensors file")
    assert store.lookup_pool(k) is None
    query = pool()[0]
    entry = {"kind": query.kind, "n_own": query.n_own}
    own = {f"q000000.{name}": t.clone() for name, t in query.tensors().items()}
    second = {f"q000001.{name}": t.clone() for name, t in query.tensors().items()}
    gap = {f"q000002.{name}": t.clone() for name, t in query.tensors().items()}

    def doc(**changes: object) -> dict[str, object]:
        return {"format": sc.POOL_FORMAT, "key": k, "queries": [entry], **changes}

    cases: tuple[tuple[object, dict[str, torch.Tensor], object], ...] = (
        (doc(), own, {}),  # no metadata
        (doc(), own, {sc.POOL_METADATA: "not json"}),  # a bad header
        ([], own, None),
        ({"format": sc.POOL_FORMAT, "key": k}, own, None),
        (doc(format="rinv-pool/1"), own, None),
        (doc(key="4" * 64), own, None),
        (doc(queries={}), own, None),
        (doc(queries=[[]]), own, None),
        (doc(queries=[{**entry, "extra": 1}]), own, None),
        (doc(queries=[{**entry, "kind": 1}]), own, None),
        (doc(queries=[{**entry, "n_own": True}]), own, None),
        (doc(queries=[{**entry, "n_own": "1"}]), own, None),
        (doc(), {k2: v for k2, v in own.items() if not k2.endswith(".pending")}, None),
        (doc(), {**own, "q000000.nope": query.pending.clone()}, None),  # an unknown field
        (doc(), {**own, "stray": query.pending.clone()}, None),  # not a query tensor
        (doc(), {**own, **second}, None),  # a query the document does not name
        (doc(queries=[entry, entry]), {**own, **gap}, None),  # a gap in the indexes
    )
    for document, tensors, metadata in cases:
        write_pool(path, document, tensors, metadata)
        assert store.lookup_pool(k) is None, (document, sorted(tensors))
    write_pool(path, doc(queries=[entry, entry]), {**own, **second})
    assert len(store.lookup_pool(k) or []) == 2
    # a tensor of a dtype the pool never holds (uint8), in an otherwise good file
    body = sc._pack_tensors(own, {sc.POOL_METADATA: json.dumps(doc())})
    size = int.from_bytes(body[:8], "little")
    header = json.loads(body[8 : 8 + size])
    header["q000000.zzz"] = {
        "dtype": "U8",
        "shape": [1],
        "data_offsets": [len(body) - 8 - size] * 2,
    }
    header["q000000.zzz"]["data_offsets"][1] += 1
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(len(text).to_bytes(8, "little") + text + body[8 + size :] + b"\x00")
    assert store.lookup_pool(k) is None


def test_a_pool_is_neither_read_nor_written_in_an_untrusted_directory(tmp_path: Path) -> None:
    notes: list[str] = []
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    store = sc.RinvCache(shared, notes.append)
    k = "5" * 64
    store.store_pool(k, pool()[:1])
    assert not list(shared.iterdir())
    write_pool(
        shared / f"pool-{k}.safetensors", {"format": sc.POOL_FORMAT, "key": k, "queries": []}, {}
    )
    assert store.lookup_pool(k) is None
    assert notes


def test_a_pool_that_cannot_be_written_is_not_stored(tmp_path: Path) -> None:
    notes: list[str] = []
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    try:
        sc.RinvCache(locked / "cache", notes.append).store_pool("6" * 64, pool()[:1])
    finally:
        locked.chmod(0o700)
    assert notes == ["the R-inv pool cannot be written: not stored"]


def test_the_default_pool_is_encoded_once_and_then_read_from_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nets, g = networks(), game()
    plain = wh.rinv_pool(wh.parse_args(["--dex", "d", "--rinv-views", "5"]), nets, g)
    args = wh.parse_args(
        ["--dex", "d", "--rinv-views", "5", "--rinv-cache", str(tmp_path / "cache")]
    )
    calls: list[int] = []
    encode = queries.encode_pool

    def counted(*a: Any, **k: Any) -> Any:
        calls.append(1)
        return encode(*a, **k)

    monkeypatch.setattr(queries, "encode_pool", counted)
    first = wh.rinv_pool(args, nets, g)
    assert calls == [1, 1]
    again = wh.rinv_pool(args, nets, g)
    assert calls == [1, 1]
    assert same_queries(first, plain)
    assert same_queries(again, plain)
    key = sc.pool_key(wh.rinv_pool_identity(args, nets, g))
    assert (tmp_path / "cache" / f"pool-{key}.safetensors").is_file()
    other = wh.parse_args(
        ["--dex", "d", "--rinv-views", "6", "--rinv-cache", str(tmp_path / "cache")]
    )
    wh.rinv_pool(other, nets, g)
    assert calls == [1, 1, 1, 1]
