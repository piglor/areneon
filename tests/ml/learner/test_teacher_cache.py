"""The teacher's encoded examples are made once and read from a cache beside the stream, and the
no-gradient scoring passes may run in batches of their own size.

The cache changes the time a fetch takes and never a value: the steps of any draw are the bytes
the uncached path gives. The scoring batch is operational and off by default; another batch size
changes a row's output at float rounding only."""

from __future__ import annotations

import gc
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner import imitation, teacher_cache, teacher_marker
from areneon_ml.learner.imitation import DrawStream, TeacherSet, open_teacher
from areneon_ml.learner.trainer import Learner, LearnerError
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.network import ROLES

from tests.ml.learner.support import make_stream, networks, tiny_config
from tests.ml.learner.test_anchor import anchored, other_anchors
from tests.ml.learner.test_trainer import trajs
from tests.ml.model.support import game

CPU = torch.device("cpu")
TEACHER_ID = "damage-aware@v3"
#: Another batch size is not bit-equal even on a CPU (the matrix kernels sum in another order): the
#: difference measured is of float32 rounding, far below what a decision or a gradient resolves.
ROUNDING = 1e-5


def encoders() -> dict[str, Encoder]:
    return {role: Encoder(game(), tiny_config().model.encoder) for role in ROLES}


def stream_in(directory: Path) -> tuple[Path, dict[str, Any], str]:
    directory.mkdir(parents=True, exist_ok=True)
    text, manifest = make_stream(policy=TEACHER_ID)
    path = directory / "stream.jsonl"
    path.write_text(text)
    return path, manifest, sha256_hex(jcs(manifest))


def opened(directory: Path) -> TeacherSet:
    path, manifest, digest = stream_in(directory)
    return open_teacher(path, manifest, digest, encoders())


def uncached(source: TeacherSet) -> TeacherSet:
    """The same stream read without a cache: the path before it existed."""
    return TeacherSet(source._stream, source._offsets, source._encoder)


def blobs(steps: Any) -> list[bytes]:
    return [teacher_cache.one_blob(s) for s in steps]


def caches(directory: Path) -> list[Path]:
    return sorted(directory.glob("encoded-*.bin"))


class Encodes:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = imitation._encode

        def counted(encoder: Any, example: dict[str, Any]) -> Any:
            self.count += 1
            return real(encoder, example)

        monkeypatch.setattr(imitation, "_encode", counted)


@pytest.fixture
def encodes(monkeypatch: pytest.MonkeyPatch) -> Encodes:
    return Encodes(monkeypatch)


def test_the_first_fetch_builds_the_cache_and_a_later_process_encodes_nothing(
    tmp_path: Path, encodes: Encodes
) -> None:
    first = opened(tmp_path)
    assert caches(tmp_path) == []
    picked = DrawStream(7, 3).draw(len(first), 20)
    got = first.fetch(picked)
    assert len(caches(tmp_path)) == 1
    built = encodes.count
    assert built >= len(first)  # every Battle example, once

    second = opened(tmp_path)  # a new process: a new set over the same files
    again = second.fetch(picked)
    assert encodes.count == built  # nothing was encoded
    assert blobs(again) == blobs(got)


def test_the_cached_steps_are_the_uncached_bytes_in_the_drawn_order(tmp_path: Path) -> None:
    source = opened(tmp_path)
    plain = uncached(source)
    for update in range(3):
        picked = DrawStream(11, update).draw(len(source), 30)
        cached = source.fetch(picked)
        assert [s.chosen for s in cached] == [s.chosen for s in plain.fetch(picked)]
        assert blobs(cached) == blobs(plain.fetch(picked))
    everything = list(range(len(source)))
    assert blobs(opened(tmp_path).fetch(everything)) == blobs(plain.fetch(everything))
    assert blobs(source.fetch([5, 1, 5])) == blobs(plain.fetch([5, 1, 5]))


def test_a_prefetch_after_the_cache_exists_gives_the_same_steps(tmp_path: Path) -> None:
    opened(tmp_path).fetch([0])  # build
    source = opened(tmp_path)
    picked = DrawStream(2, 0).draw(len(source), 25)
    pending = source.prefetch(picked)
    assert pending is not None
    pending.join()
    assert source.prefetched == 25
    assert blobs(source.fetch(picked)) == blobs(uncached(source).fetch(picked))


def test_a_prefetch_before_the_cache_exists_still_builds_it_at_the_fetch(tmp_path: Path) -> None:
    source = opened(tmp_path)
    picked = DrawStream(2, 0).draw(len(source), 25)
    pending = source.prefetch(picked)
    assert pending is not None
    pending.join()
    assert caches(tmp_path) == []
    assert blobs(source.fetch(picked)) == blobs(uncached(source).fetch(picked))
    assert len(caches(tmp_path)) == 1


def damage_body(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 4] ^= 0xFF
    path.write_bytes(bytes(data))


def damage_truncated(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-5])


def damage_empty(path: Path) -> None:
    path.write_bytes(b"")


def damage_footer_length(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-8] + (2**40).to_bytes(8, "little"))


def damage_not_json(path: Path) -> None:
    data = path.read_bytes()
    length = int.from_bytes(data[-8:], "little")
    path.write_bytes(data[: -8 - length] + b"x" * length + data[-8:])


def damage_unsealed(path: Path) -> None:
    data = path.read_bytes()
    length = int.from_bytes(data[-8:], "little")
    footer = json.loads(data[-8 - length : -8])
    footer["sha256"] = "0" * 64
    new = jcs(footer)
    path.write_bytes(data[: -8 - length] + new + len(new).to_bytes(8, "little"))


def _resealed(path: Path, change: Any) -> None:
    data = path.read_bytes()
    length = int.from_bytes(data[-8:], "little")
    footer = json.loads(data[-8 - length : -8])
    del footer["sha256"]
    change(footer)
    new = jcs({**footer, "sha256": sha256_hex(jcs(footer))})
    path.write_bytes(data[: -8 - length] + new + len(new).to_bytes(8, "little"))


def damage_other_key(path: Path) -> None:
    _resealed(path, lambda f: f["key"].update(stream_bytes=1))


def damage_other_format(path: Path) -> None:
    _resealed(path, lambda f: f.update(format="teacher-encoded/2"))


def damage_places(path: Path) -> None:
    _resealed(path, lambda f: f["places"].pop())


def damage_gap(path: Path) -> None:
    _resealed(path, lambda f: f["places"][1].__setitem__(0, f["places"][1][0] + 1))


def damage_wrong_digest(path: Path) -> None:
    _resealed(path, lambda f: f.update(body_sha256="0" * 64))


@pytest.mark.parametrize(
    "damage",
    [
        damage_body,
        damage_truncated,
        damage_empty,
        damage_footer_length,
        damage_not_json,
        damage_unsealed,
        damage_other_key,
        damage_other_format,
        damage_places,
        damage_gap,
        damage_wrong_digest,
    ],
)
def test_a_cache_that_is_not_whole_is_not_used_and_is_built_again(
    tmp_path: Path, encodes: Encodes, damage: Any
) -> None:
    source = opened(tmp_path)
    picked = DrawStream(3, 1).draw(len(source), 20)
    expected = blobs(source.fetch(picked))
    (path,) = caches(tmp_path)
    damage(path)
    before = encodes.count
    again = opened(tmp_path)
    assert blobs(again.fetch(picked)) == expected
    assert encodes.count > before  # it did not trust the file
    (rebuilt,) = caches(tmp_path)
    key = again._cache_key
    assert key is not None
    assert teacher_cache.open_cache(tmp_path, key, len(again)) is not None
    assert rebuilt == path


def test_the_cache_is_keyed_by_the_stream_the_encoder_and_the_code(tmp_path: Path) -> None:
    source = opened(tmp_path)
    key = source._cache_key
    assert key is not None
    base = teacher_cache.cache_path(tmp_path, key)
    for change in (
        {"stream_sha256": "f" * 64},
        {"stream_bytes": key["stream_bytes"] + 1},
        {"training_set_hash": "f" * 64},
        {"code_sha256": "f" * 64},
        {"libraries": {**key["libraries"], "torch": "0"}},
        {"encoders": {**key["encoders"], "battle": {"engine_data_hash": "0", "version": "x"}}},
    ):
        assert teacher_cache.cache_path(tmp_path, {**key, **change}) != base
    assert key == teacher_marker.marker_key(
        training_set_hash=key["training_set_hash"],
        stream_sha256=key["stream_sha256"],
        stream_bytes=key["stream_bytes"],
        encoders=encoders(),
    )


def test_a_cache_of_another_example_count_is_not_used(tmp_path: Path) -> None:
    source = opened(tmp_path)
    source.fetch([0])
    key = source._cache_key
    assert key is not None
    assert teacher_cache.open_cache(tmp_path, key, len(source)) is not None
    assert teacher_cache.open_cache(tmp_path, key, len(source) + 1) is None
    assert teacher_cache.open_cache(tmp_path / "nowhere", key, len(source)) is None


def test_a_directory_that_cannot_take_the_cache_does_not_fail_the_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise OSError("read-only")

    source = opened(tmp_path)
    expected = blobs(uncached(source).fetch([0, 3, 4]))
    monkeypatch.setattr(tempfile, "mkstemp", refuse)
    assert blobs(source.fetch([0, 3, 4])) == expected
    assert caches(tmp_path) == []


def test_a_failed_write_is_tried_once_and_every_later_fetch_reads_only_its_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encodes: Encodes
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no space left")

    source = opened(tmp_path)
    monkeypatch.setattr(os, "replace", refuse)  # after the whole stream was encoded and written
    source.fetch([0, 1])
    first = encodes.count
    assert first >= len(source)  # the one attempt encoded the whole stream
    source.fetch([2, 3, 4])
    assert encodes.count == first + 3  # the draw only: no second build
    source.fetch([5])
    assert encodes.count == first + 4
    assert caches(tmp_path) == []
    assert list(tmp_path.glob(".encoded-*")) == []


def test_a_write_that_fails_part_way_is_tried_once_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encodes: Encodes
) -> None:
    real = teacher_cache.one_blob
    calls = {"n": 0}

    def failing(step: Any) -> bytes:
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("no space left")
        return real(step)

    source = opened(tmp_path)
    monkeypatch.setattr(teacher_cache, "one_blob", failing)
    source.fetch([0])
    first = encodes.count
    source.fetch([1, 2])
    assert encodes.count == first + 2
    assert calls["n"] == 3  # not tried again
    assert list(tmp_path.glob(".encoded-*")) == []
    assert caches(tmp_path) == []


def test_a_successful_write_removes_the_caches_of_other_keys_and_only_those(
    tmp_path: Path,
) -> None:
    other = tmp_path / ("encoded-" + "a" * 64 + ".bin")
    other.write_bytes(b"older code identity")
    keep = [tmp_path / ("verified-" + "a" * 64 + ".json"), tmp_path / "stream.jsonl.bak"]
    for path in keep:
        path.write_bytes(b"x")
    source = opened(tmp_path)
    source.fetch([0])
    (mine,) = caches(tmp_path)
    assert mine != other
    assert not other.exists()
    assert all(path.exists() for path in keep)
    opened(tmp_path).fetch([0])  # a later process finds its own and removes nothing
    assert caches(tmp_path) == [mine]


def test_a_killed_writers_stale_partial_is_removed_and_a_fresh_one_is_kept(tmp_path: Path) -> None:
    stale = tmp_path / ".encoded-old.partial"
    fresh = tmp_path / ".encoded-new.partial"
    stale.write_bytes(b"x")
    fresh.write_bytes(b"x")
    old = fresh.stat().st_mtime - 2 * teacher_cache.STALE_PARTIAL_SECONDS
    os.utime(stale, (old, old))
    opened(tmp_path).fetch([0])
    assert not stale.exists()
    assert fresh.exists()


def test_an_empty_set_has_an_empty_whole_cache(tmp_path: Path) -> None:
    key = {"a": 1}
    written = teacher_cache.write_cache(tmp_path, key, [])
    assert written is not None
    assert len(written) == 0
    again = teacher_cache.open_cache(tmp_path, key, 0)
    assert again is not None
    assert again.read([]) == ()


def test_a_set_with_no_key_encodes_every_fetch_and_writes_nothing(
    tmp_path: Path, encodes: Encodes
) -> None:
    plain = uncached(opened(tmp_path))
    plain.fetch([0, 1])
    plain.fetch([0, 1])
    assert encodes.count >= 4
    assert caches(tmp_path) == []


def test_the_draw_is_not_changed_by_the_cache() -> None:
    assert DrawStream(5, 2).draw(50, 10) == DrawStream(5, 2).draw(50, 10)
    # the draw reads the set's length only: a cached set and an uncached one draw the same
    assert DrawStream(5, 2).draw(55, 55)[:3] == DrawStream(5, 2).draw(55, 3)


# -- the scoring passes in batches of their own size -----------------------------------------


def battle_steps(learner: Learner) -> list[Any]:
    return [s for t in trajs(learner.config) if t.role == "battle" for s in t.steps]


def test_the_scoring_batch_is_validated_and_is_the_pass_size() -> None:
    with pytest.raises(LearnerError, match="scoring batch"):
        Learner(tiny_config(), networks(tiny_config()), CPU, score_batch=0)
    assert Learner(tiny_config(), networks(tiny_config()), CPU, score_batch=7)._pass_size() == 7
    both = Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=4, score_batch=64)
    assert both._pass_size() == 64
    assert Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=4)._pass_size() == 4


def test_every_rows_frozen_score_is_the_same_to_rounding_in_any_batch_size() -> None:
    small = Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=3)
    large = Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=3, score_batch=1000)
    steps = battle_steps(small)
    assert len(steps) > 9
    for role in ROLES:
        mine = [s for t in trajs(small.config) if t.role == role for s in t.steps]
        a, b = small._score(role, mine), large._score(role, mine)
        assert torch.allclose(a[0], b[0], rtol=0, atol=ROUNDING)
        assert torch.allclose(a[1], b[1], rtol=0, atol=ROUNDING)


def test_every_rows_anchor_score_is_the_same_to_rounding_in_any_batch_size() -> None:
    small = Learner(anchored(), networks(anchored()), CPU, other_anchors(), micro_batch=3)
    large = Learner(
        anchored(), networks(anchored()), CPU, other_anchors(), micro_batch=3, score_batch=1000
    )
    steps = battle_steps(small)
    a = small._anchor_scores("battle", steps)
    b = large._anchor_scores("battle", steps)
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert torch.allclose(x, y, rtol=0, atol=ROUNDING)


def test_the_teacher_cross_entropy_is_the_same_to_rounding_in_any_batch_size(
    tmp_path: Path,
) -> None:
    steps = opened(tmp_path).fetch(range(40))
    small = Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=3)
    large = Learner(tiny_config(), networks(tiny_config()), CPU, micro_batch=3, score_batch=1000)
    (ce_small, hits_small), (ce_large, hits_large) = (
        small._imitation_eval(steps),
        large._imitation_eval(steps),
    )
    assert ce_small == pytest.approx(ce_large, abs=ROUNDING)
    assert hits_small == hits_large


def test_a_cache_keeps_no_object_per_example_for_the_garbage_collector(tmp_path: Path) -> None:
    """A full collection rescans every tracked object, and a fetch lands one in the middle of the
    update: the cache's places are flat arrays, so a cache of any size adds no tracked object."""
    source = opened(tmp_path)
    source.fetch([0])  # builds the cache
    cache = source._cache
    assert cache is not None
    count = 20_000
    places = [[8 * i, 8] for i in range(count)]  # the tracked lists the footer is read into
    gc.collect()
    before = len(gc.get_objects())
    held = teacher_cache.EncodedCache(cache.path, places)
    del places
    gc.collect()
    assert len(held) == count
    assert len(gc.get_objects()) - before < count // 100
    # the places read are the places given
    assert (held._at[7], held._size[7]) == (56, 8)


def test_a_fetch_after_warm_up_runs_no_full_collection(tmp_path: Path) -> None:
    source = opened(tmp_path)
    source.fetch([0])  # builds the cache
    expected = blobs(uncached(source).fetch([0, 1, 2]))
    generations: list[int] = []

    def count(phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            generations.append(info["generation"])

    gc.collect()
    gc.callbacks.append(count)
    try:
        found = source.fetch([0, 1, 2])
    finally:
        gc.callbacks.remove(count)
    assert 2 not in generations
    assert blobs(found) == expected  # the bytes are the uncached path's
