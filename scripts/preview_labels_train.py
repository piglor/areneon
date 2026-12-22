"""Trains a separate Team Preview network on label games and scores it (torch; docs/preview-labels-plan.md).

It runs inside the older checkout the frozen pair was trained with, on that checkout's own network, encoder and checkpoint code. The
input is the ordinary Team Preview query; the label is our own choice and the game's result.

    python preview_labels_train.py train   --job JOB.json      one network: trains it, writes the exported pair and its numbers
    python preview_labels_train.py score   --job JOB.json      a pair's win chances (or play probabilities) for given queries

The score of a choice (ordered leads, unordered back two) is the average of the network's scores of its two back orders. Score plus the
network's value output is the log odds of winning. To play, scores are multiplied by 5. The copied network starts with its score layer
divided by 5, so that the untrained export plays exactly as the original does.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import random
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_ml.checkpoint.files import checkpoint_bytes, load_checkpoint, write_checkpoint
from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ModelConfig, PolicyNetwork
from areneon_ml.worker.view import encoder_input

#: Scores times this are the logits the network plays with: 5 points better near 50% is about e times as likely.
PLAY_SCALE = 5.0
SHARED_TRUNK = "shared_trunk"


def read_lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] != "design":
                yield row


# ---- the network, its start and its export ----


def separate(network: PolicyNetwork, game: GameData) -> PolicyNetwork:
    """The same weights in a network made without the shared trunk."""
    source = network.config.as_dict()
    options = {k: v for k, v in source.get("options", {}).items() if k != SHARED_TRUNK}
    config = ModelConfig.from_dict(
        {k: v for k, v in source.items() if k != "options"}
        | ({"options": options} if options else {})
    )
    made = PolicyNetwork(network.role, game, config)
    made.load_state_dict(network.state_dict(), strict=True)
    return made.eval()


def scale_scores(network: PolicyNetwork, factor: float) -> PolicyNetwork:
    """A copy whose score of every order is multiplied by `factor`. The value output is unchanged."""
    out = copy.deepcopy(network)
    last = out.score[-1]
    if not isinstance(last, torch.nn.Linear):
        raise TypeError("the score's last layer is not linear")
    with torch.no_grad():
        last.weight.mul_(factor)
        last.bias.mul_(factor)
    return out


def load_pair(run_dir: Path, pair: Mapping[str, str], game: GameData) -> dict[str, PolicyNetwork]:
    """Both networks of a pair, each checked against its id."""
    return {
        role: load_checkpoint(
            (run_dir / f"checkpoints/{pair[role]}.safetensors").read_bytes(), game, pair[role], role
        )
        for role in ("preview", "battle")
    }


def without_shared_trunk(config: Mapping[str, Any]) -> dict[str, Any]:
    """The run config of a pair with two separate networks: the policy worker holds a pair to the options stated there."""
    out: dict[str, Any] = json.loads(json.dumps(config))
    options = out["model"].get("options", {})
    options.pop(SHARED_TRUNK, None)
    if not options:
        out["model"].pop("options", None)
    return out


def export_pair(
    run_dir: Path, trained: PolicyNetwork, battle: PolicyNetwork, game: GameData
) -> dict[str, str]:
    """Writes the playing form of the trained Preview network and the unchanged Battle weights, both without the shared trunk."""
    networks = {"preview": scale_scores(trained, PLAY_SCALE), "battle": separate(battle, game)}
    return {
        role: write_checkpoint(run_dir, checkpoint_bytes(net.cpu(), game))
        for role, net in networks.items()
    }


# ---- the data ----


@dataclasses.dataclass(frozen=True)
class Example:
    """One matchup: its query and, for each choice played, the rows of its two back orders and the result."""

    query: EncodedQuery
    orders: tuple[tuple[int, int], ...]
    results: tuple[float, ...]


def both_backs(order: str, index: Mapping[str, int]) -> tuple[int, int]:
    return index[order], index[order[:2] + order[3] + order[2]]


def order_index(query: Mapping[str, Any]) -> dict[str, int]:
    return {c["choice"].removeprefix("team "): k for k, c in enumerate(query["candidates"])}


def read_examples(
    encoder: Encoder, labels: Path, queries: Path, variant: str
) -> tuple[list[tuple[int, Example]], list[Example]]:
    """The training matchups with their numbers, and the kept-back ones, in the matchups' order. A failed game is left out."""
    asked = {
        row["id"]: row["query"]
        for row in read_lines(queries)
        if row["id"].startswith(f"{variant}-")
    }
    rows = sorted(read_lines(labels), key=lambda row: int(row["id"].removeprefix("label-")))
    train: list[tuple[int, Example]] = []
    kept: list[Example] = []
    for row in rows:
        query = asked[f"{variant}-{row['id'].removeprefix('label-')}"]
        index = order_index(query)
        played = [
            (both_backs(choice["order"], index), score / 2)
            for choice, score, failed in zip(
                row["choices"], row["scores"], row["failed"], strict=True
            )
            if not failed
        ]
        if played:
            orders, results = zip(*played, strict=True)
            example = Example(encoder.encode(encoder_input(query)), orders, results)
            if row["kept_back"]:
                kept.append(example)
            else:
                train.append((int(row["id"].removeprefix("label-")), example))
    return train, kept


def to_device(batch: Batch, device: str) -> Batch:
    fields = {f.name: getattr(batch, f.name) for f in dataclasses.fields(batch)}
    moved: dict[str, Any] = {
        k: v.to(device) for k, v in fields.items() if isinstance(v, torch.Tensor)
    }
    return dataclasses.replace(batch, **moved)


def log_odds(
    network: PolicyNetwork,
    queries: Sequence[EncodedQuery],
    orders: Sequence[Sequence[tuple[int, int]]],
    device: str,
) -> torch.Tensor:
    """The log odds of winning of every listed choice, one matchup after another."""
    output = network(to_device(collate(queries), device))
    row = torch.tensor([k for k, of in enumerate(orders) for _ in of], device=device)
    backs = torch.tensor([pair for of in orders for pair in of], device=device)
    scores = (output.logits[row, backs[:, 0]] + output.logits[row, backs[:, 1]]) / 2
    odds: torch.Tensor = scores + output.value[row]
    return odds


# ---- training ----


def mean_loss(network: PolicyNetwork, examples: Sequence[Example], size: int, device: str) -> float:
    """The mean error over the games of `examples`."""
    network.eval()
    total, games = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(examples), size):
            part = examples[start : start + size]
            odds = log_odds(network, [e.query for e in part], [e.orders for e in part], device)
            target = torch.tensor([r for e in part for r in e.results], device=device)
            total += float(
                torch.nn.functional.binary_cross_entropy_with_logits(odds, target, reduction="sum")
            )
            games += len(target)
    return total / games


def constant_loss(examples: Sequence[Example]) -> float:
    """The error of the best single win chance for every game: what a network that learned nothing reaches."""
    target = torch.tensor([r for e in examples for r in e.results])
    odds = torch.logit(target.mean(), eps=1e-6).expand_as(target)
    return float(torch.nn.functional.binary_cross_entropy_with_logits(odds, target))


def fit(
    network: PolicyNetwork,
    train: Sequence[Example],
    kept: Sequence[Example],
    settings: Mapping[str, Any],
    device: str,
) -> tuple[PolicyNetwork, dict[str, Any]]:
    """Trains a copy; keeps the weights of the pass with the smallest error on the kept-back matchups."""
    model = copy.deepcopy(network).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    size, rng = settings["matchups_per_step"], random.Random(settings["seed"])
    best, best_state, best_pass = float("inf"), copy.deepcopy(model.state_dict()), 0
    history: list[dict[str, float]] = [
        {
            "kept_back": mean_loss(model, kept, size, device),
            "training": mean_loss(model, train, size, device),
        }
    ]
    for number in range(1, settings["most_passes"] + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        for start in range(0, len(order), size):
            part = [train[k] for k in order[start : start + size]]
            odds = log_odds(model, [e.query for e in part], [e.orders for e in part], device)
            target = torch.tensor([r for e in part for r in e.results], device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(odds, target)
            optimiser.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["largest_gradient"])
            optimiser.step()
        history.append(
            {
                "kept_back": mean_loss(model, kept, size, device),
                "training": mean_loss(model, train, size, device),
            }
        )
        if history[-1]["kept_back"] < best:
            best, best_state, best_pass = (
                history[-1]["kept_back"],
                copy.deepcopy(model.state_dict()),
                number,
            )
        if number >= settings["least_passes"] and number - best_pass >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    report = {
        "matchups": len(train),
        "passes": len(history) - 1,
        "best_pass": best_pass,
        "history": history,
        "kept_back_loss": best,
        "training_loss": history[best_pass]["training"],
        "untrained_training_loss": history[0]["training"],
        "constant_training_loss": constant_loss(train),
        "constant_kept_back_loss": constant_loss(kept),
    }
    return model.eval().cpu(), report


# ---- the two commands ----


def game_data(path: str) -> GameData:
    return GameData.from_table(json.loads(Path(path).read_text(encoding="utf-8")))


def train_command(job: Mapping[str, Any]) -> dict[str, Any]:
    game = game_data(job["engine_data"])
    run_dir = Path(job["run_dir"])
    pair = load_pair(run_dir, job["pair"], game)
    start = scale_scores(separate(pair["preview"], game), 1 / PLAY_SCALE)
    encoder = Encoder(game, start.config.encoder)
    train, kept = read_examples(encoder, Path(job["labels"]), Path(job["queries"]), job["variant"])
    # A smaller share of the games: the first so many matchups, less their kept-back ones, which stay the same for every share.
    used = [example for number, example in train if number < job.get("matchups", number + 1)]
    trained, report = fit(start, used, kept, job["settings"], job["device"])
    export = Path(job["export_dir"])
    export.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dir / "run-config.json").read_text(encoding="utf-8"))
    (export / "run-config.json").write_text(json.dumps(without_shared_trunk(config)))
    return report | {"pair": export_pair(export, trained, pair["battle"], game)}


def score_command(job: Mapping[str, Any]) -> dict[str, Any]:
    """For each query, in the 360 orders' own numbering: the play probabilities, and the win chance of each asked choice."""
    game = game_data(job["engine_data"])
    network = load_pair(Path(job["run_dir"]), job["pair"], game)["preview"]
    encoder = Encoder(game, network.config.encoder)
    wanted: dict[str, list[str]] = job["wanted"]
    out: dict[str, Any] = {}
    with torch.no_grad():
        for row in read_lines(Path(job["queries"])):
            if row["id"] not in wanted:
                continue
            output = network(collate([encoder.encode(encoder_input(row["query"]))]))
            index, logits = order_index(row["query"]), output.logits[0]
            backs = [both_backs(order, index) for order in wanted[row["id"]]]
            chances = [
                torch.sigmoid((logits[a] + logits[b]) / 2 / PLAY_SCALE + output.value[0])
                for a, b in backs
            ]
            out[row["id"]] = {
                "win": [float(c) for c in chances],
                "play": [float(p) for p in logits.softmax(-1)],
            }
    if set(out) != set(wanted):
        raise ValueError("a wanted query is not in the file")
    return out


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "score"])
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    torch.manual_seed(0)
    result = (train_command if args.command == "train" else score_command)(job)
    out = Path(job["out"])
    partial = out.with_name(out.name + ".partial")
    partial.write_text(json.dumps(result))
    partial.replace(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
