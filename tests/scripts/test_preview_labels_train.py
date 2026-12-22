"""Training the separate Team Preview network: its start, its export, what it learns from, and that it can learn at all."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import copy
import itertools
import json
import random
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.checkpoint.files import checkpoint_bytes, load_checkpoint, write_checkpoint
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.network import (
    ModelConfig,
    PolicyNetwork,
    TrunkError,
    check_shared_trunk,
    init_network,
    tie_trunk,
)
from areneon_ml.model.scorer import NetworkScorer
from areneon_ml.worker.view import encoder_input

from scripts import preview_labels_train as plt
from tests.ml.helpers import ENGINE_DATA, game, preview_query
from tests.ml.model.support import TINY_MODEL

ORDERS = ["".join(map(str, order)) for order in itertools.permutations(range(1, 7), 4)]
SHARED = ModelConfig.from_dict({**TINY_MODEL.as_dict(), "options": {"shared_trunk": True}})


def _query(foe: int = 0) -> dict[str, Any]:
    """The sample Team Preview query with all 360 orders; the opponent's first `foe` Pokemon are replaced by others."""
    query = preview_query(candidates=[{"choice": f"team {o}", "pending": False} for o in ORDERS])
    query = copy.deepcopy(query)
    log = query["observation"]["log"]
    mine = query["observation"]["player"]
    theirs = [
        k for k, line in enumerate(log) if line.startswith("|poke|") and line.split("|")[2] != mine
    ]
    others = ("Garchomp", "Incineroar", "Milotic", "Tyranitar", "Dragonite", "Lucario")
    for k, name in list(zip(theirs, others, strict=True))[:foe]:
        log[k] = "|".join([*log[k].split("|")[:3], f"{name}, L50, M", ""])
    return query


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, dict[str, str], dict[str, PolicyNetwork]]:
    """A run directory with a shared-trunk pair."""
    networks = {
        role: init_network(role, game(), SHARED, seed=k)
        for k, role in enumerate(("battle", "preview"))
    }
    tie_trunk(networks["battle"], networks["preview"])
    ids = {
        role: write_checkpoint(tmp_path, checkpoint_bytes(net, game()))
        for role, net in networks.items()
    }
    (tmp_path / "run-config.json").write_text(json.dumps({"model": SHARED.as_dict()}))
    return tmp_path, ids, {role: net.eval() for role, net in networks.items()}


def test_the_untrained_export_plays_exactly_as_the_original(
    pair: tuple[Path, dict[str, str], dict[str, PolicyNetwork]], tmp_path: Path
) -> None:
    run_dir, ids, networks = pair
    loaded = plt.load_pair(run_dir, ids, game())
    start = plt.scale_scores(plt.separate(loaded["preview"], game()), 1 / plt.PLAY_SCALE)
    made = plt.export_pair(tmp_path / "export", start, loaded["battle"], game())
    assert not set(made.values()) & set(ids.values())
    exported = plt.load_pair(tmp_path / "export", made, game())
    view = encoder_input(_query())
    before = NetworkScorer(game(), networks).evaluate(view)
    after = NetworkScorer(game(), exported).evaluate(view)
    assert after[0] == pytest.approx(before[0], abs=1e-7) and after[1] == before[1]
    # A group's playing probability is the sum over its two back orders, the same for both.
    index = {o: k for k, o in enumerate(ORDERS)}
    for order in ("1234", "6531"):
        a, b = plt.both_backs(order, index)
        assert {ORDERS[a], ORDERS[b]} == {order, order[:2] + order[3] + order[2]}
        assert after[0][a] + after[0][b] == pytest.approx(before[0][a] + before[0][b], abs=1e-7)
    # The Battle weights are the original's under a new id.
    old, new = networks["battle"].state_dict(), exported["battle"].state_dict()
    assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)


def test_todays_reader_takes_the_export_and_refuses_the_half_measures(
    pair: tuple[Path, dict[str, str], dict[str, PolicyNetwork]], tmp_path: Path
) -> None:
    _run_dir, _ids, networks = pair
    changed = copy.deepcopy(networks["preview"])
    with torch.no_grad():
        changed.aggregate.add_(1.0)
    with pytest.raises(TrunkError, match="tensors"):  # a shared-trunk pair with a retrained Preview
        check_shared_trunk({"battle": networks["battle"], "preview": changed})
    alone = plt.separate(changed, game())
    with pytest.raises(TrunkError, match="only one"):  # the option in one file only
        check_shared_trunk({"battle": networks["battle"], "preview": alone})
    check_shared_trunk({"battle": plt.separate(networks["battle"], game()), "preview": alone})
    # The run config stated beside the export has the pair's options.
    config = {"model": SHARED.as_dict()}
    without = plt.without_shared_trunk(config)
    assert "options" not in without["model"] and "options" in config["model"]
    data = checkpoint_bytes(alone, game())
    ident = write_checkpoint(tmp_path, data)
    load_checkpoint(data, game(), ident, "preview", ModelConfig.from_dict(without["model"]))
    kept = plt.without_shared_trunk(
        {"model": {"options": {"shared_trunk": True, "separate_value": "detached"}}}
    )
    assert kept["model"]["options"] == {"separate_value": "detached"}


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in [{"id": "design"}, *rows]))
    return path


def test_examples_hold_our_choice_and_the_result_and_leave_failed_games_out(tmp_path: Path) -> None:
    choices = [{"order": "1234"}, {"order": "5612"}]
    rows = [
        {
            "id": "label-10",
            "choices": choices,
            "scores": [2, 0],
            "failed": [False, False],
            "kept_back": False,
        },
        {
            "id": "label-2",
            "choices": choices,
            "scores": [1, 0],
            "failed": [False, True],
            "kept_back": False,
        },
        {
            "id": "label-3",
            "choices": choices,
            "scores": [0, 0],
            "failed": [True, True],
            "kept_back": False,
        },
        {
            "id": "label-4",
            "choices": choices,
            "scores": [2, 2],
            "failed": [False, False],
            "kept_back": True,
        },
    ]
    queries = [
        {"id": f"{v}-{m}", "query": _query()} for v in ("full", "blind") for m in (2, 3, 4, 10)
    ]
    encoder = Encoder(game(), TINY_MODEL.encoder)
    files = (_write(tmp_path / "l", rows), _write(tmp_path / "q", queries))
    train, kept = plt.read_examples(encoder, *files, "full")
    assert [number for number, _ in train] == [2, 10] and len(kept) == 1
    assert train[0][1].results == (0.5,) and train[1][1].results == (1.0, 0.0)
    assert [ORDERS[k] for k in train[1][1].orders[1]] == ["5612", "5621"]


SETTINGS = {
    "learning_rate": 3e-3,
    "matchups_per_step": 8,
    "least_passes": 14,
    "most_passes": 30,
    "patience": 3,
    "largest_gradient": 1.0,
    "seed": 1,
}


def _planted(count: int, seed: int, learnable: bool = True) -> list[plt.Example]:
    """Matchups where one of the opponent's Pokemon decides which of two choices wins."""
    rng = random.Random(seed)
    encoder = Encoder(game(), TINY_MODEL.encoder)
    encoded = [encoder.encode(encoder_input(_query(foe))) for foe in (0, 3)]
    index = {o: k for k, o in enumerate(ORDERS)}
    orders = tuple(plt.both_backs(o, index) for o in ("1234", "5612"))
    out = []
    for _ in range(count):
        foe = rng.randrange(2)
        first = float(foe == 0) if learnable else float(rng.randrange(2))
        out.append(
            plt.Example(
                encoded[foe], orders, (first, 1 - first if learnable else float(rng.randrange(2)))
            )
        )
    return out


def test_training_learns_a_planted_opponent_effect_and_keeps_the_best_pass() -> None:
    start = plt.scale_scores(
        init_network("preview", game(), TINY_MODEL, seed=3), 1 / plt.PLAY_SCALE
    )
    before = copy.deepcopy(start.state_dict())
    trained, report = plt.fit(start, _planted(64, 1), _planted(16, 2), SETTINGS, "cpu")
    assert report["training_loss"] < 0.3 < report["constant_training_loss"]
    assert report["kept_back_loss"] == min(h["kept_back"] for h in report["history"][1:])
    assert (
        report["untrained_training_loss"]
        == report["history"][0]["training"]
        > report["training_loss"]
    )
    assert report["matchups"] == 64 and 14 <= report["passes"] <= 30
    assert all(
        torch.equal(before[k], v) for k, v in start.state_dict().items()
    )  # the original is untouched
    odds = plt.log_odds(
        trained, [e.query for e in _planted(4, 5)], [e.orders for e in _planted(4, 5)], "cpu"
    )
    assert odds.shape == (8,)


def test_training_on_noise_does_not_move_and_stops_after_the_least_passes() -> None:
    start = plt.scale_scores(
        init_network("preview", game(), TINY_MODEL, seed=3), 1 / plt.PLAY_SCALE
    )
    settings = {
        **SETTINGS,
        "learning_rate": 1e-9,
        "least_passes": 5,
        "most_passes": 12,
        "patience": 1,
    }
    _, report = plt.fit(
        start, _planted(32, 1, learnable=False), _planted(16, 2, learnable=False), settings, "cpu"
    )
    assert 5 <= report["passes"] < 12
    assert report["constant_training_loss"] - report["training_loss"] < 0.005


def test_the_commands_train_and_score_from_files(
    pair: tuple[Path, dict[str, str], dict[str, PolicyNetwork]], tmp_path: Path
) -> None:
    run_dir, ids, networks = pair
    choices = [{"order": "1234"}, {"order": "5612"}]
    rows = [
        {
            "id": f"label-{m}",
            "choices": choices,
            "scores": [2, 0],
            "failed": [False, False],
            "kept_back": m % 4 == 3,
        }
        for m in range(8)
    ]
    labels = _write(tmp_path / "labels", rows)
    queries = _write(
        tmp_path / "queries", [{"id": f"full-{m}", "query": _query(m % 6)} for m in range(8)]
    )

    def call(command: str, **job: Any) -> Any:
        job |= {
            "engine_data": str(ENGINE_DATA),
            "queries": str(queries),
            "device": "cpu",
            "out": str(tmp_path / "out.json"),
        }
        (tmp_path / "job.json").write_text(json.dumps(job))
        assert plt.main([command, "--job", str(tmp_path / "job.json")]) == 0
        return json.loads((tmp_path / "out.json").read_text())

    settings = {**SETTINGS, "least_passes": 1, "most_passes": 1}
    job = {
        "run_dir": str(run_dir),
        "pair": ids,
        "labels": str(labels),
        "export_dir": str(tmp_path / "export"),
        "variant": "full",
        "settings": settings,
    }
    report = call("train", **job, matchups=4)
    assert report["matchups"] == 3  # the first four matchups, one of them kept back
    assert "options" not in json.loads((tmp_path / "export/run-config.json").read_text())["model"]
    scored = call(
        "score",
        run_dir=str(tmp_path / "export"),
        pair=report["pair"],
        wanted={"full-2": ["1234", "2134"]},
    )
    assert list(scored) == ["full-2"] and all(0 < w < 1 for w in scored["full-2"]["win"])
    original = call("score", run_dir=str(run_dir), pair=ids, wanted={"full-0": []})
    expected = NetworkScorer(game(), networks).probabilities(encoder_input(_query(0)))
    assert original["full-0"]["play"] == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError, match="not in the file"):
        call("score", run_dir=str(run_dir), pair=ids, wanted={"full-99": []})
