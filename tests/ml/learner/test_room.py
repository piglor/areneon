"""``room.Room``: results in memory that the writer and the reader both have."""

from __future__ import annotations

import gc

import torch
from areneon_contracts.training import StreamChecker
from areneon_ml.learner import parallel
from areneon_ml.learner.data import _Collector
from areneon_ml.learner.room import ALIGN, Room

from tests.ml.learner.support import stream_of
from tests.ml.learner.test_parallel import encoders, examples_of


def blob() -> bytes:
    text, manifest = stream_of(examples_of(episodes=[(0, "p1")]))
    piece = parallel.check_bytes(
        text.encode(), 1, StreamChecker(manifest, False), _Collector(encoders())
    )
    return parallel.pack_piece(piece)


def queries(piece: parallel._Piece) -> list[dict[str, torch.Tensor]]:
    return [step.query.tensors() for steps in piece.collected.steps.values() for step in steps]


def test_a_piece_read_in_place_is_the_piece_and_is_that_memory() -> None:
    sent = blob()
    room = Room(3 * len(sent))
    places = [room.put(sent), room.put(sent)]
    assert places[0] is not None
    assert places[1] is not None
    assert places[0][1] <= places[1][0]
    view = room.read()
    plain = parallel.unpack_piece(sent)
    for start, end in (places[0], places[1]):
        assert bytes(view[start:end]) == sent
        assert (start + 8 + int.from_bytes(sent[:8], "little")) % ALIGN == 0
        found = parallel.unpack_piece(view[start:end])
        assert found.collected.scores == plain.collected.scores
        assert (found.seen, found.classes) == (plain.seen, plain.classes)
        for one, other in zip(queries(found), queries(plain), strict=True):
            assert one.keys() == other.keys()
            for name, tensor in one.items():
                assert tensor.dtype == other[name].dtype
                assert torch.equal(tensor, other[name])
    first = next(iter(queries(found)[0].values()))
    before = first.clone()
    view[places[1][0] : places[1][1]] = bytes(len(sent))
    assert not torch.equal(first, before)  # no copy


def test_what_does_not_fit_has_no_place_and_leaves_the_rest_as_it_is() -> None:
    sent = blob()
    room = Room(len(sent) + 2 * ALIGN)
    place = room.put(sent)
    assert place is not None
    assert room.put(sent) is None
    assert bytes(room.read()[place[0] : place[1]]) == sent
    room.begin(False)
    assert room.put(sent) is None
    room.begin(True)
    assert room.put(sent) == place


def test_a_room_is_free_when_no_tensor_of_it_is_left() -> None:
    sent = blob()
    room = Room(2 * len(sent))
    assert room.free()
    place = room.put(sent)
    assert place is not None
    view = room.read()
    piece = parallel.unpack_piece(view[place[0] : place[1]])
    tensor = queries(piece)[-1]["mon_num"][:1]
    del view, piece
    gc.collect()
    assert not room.free()
    del tensor
    assert room.free()


def test_a_room_is_not_free_while_results_of_any_generation_before_are_left() -> None:
    sent = blob()
    room = Room(2 * len(sent))
    place = room.put(sent)
    assert place is not None
    held = room.read()[place[0] : place[1]]
    for _ in range(2):  # generations whose results go through the pipe
        assert not room.free()
        room.read()
    assert bytes(held) == sent
    del held
    assert room.free()
