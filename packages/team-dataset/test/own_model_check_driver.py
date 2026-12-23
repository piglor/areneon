"""The training loop's side of ``own-model-check.python.test.ts``: the real driver, whose play is a
stand-in and whose revocation is the real call to Node.

It plays two generations natively, declares and records a check that found a difference, starts the
driver again for two more, and prints what the run then holds. The standing files the driver hands
to the play script are kept, for the test to resume from. Without a result to record it stops after
the two generations: ``run-archive-native.python.test.ts`` archives that run.
"""

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import native_check_result_text
from areneon_ml.loop import layout, own_model_check
from areneon_ml.loop.backend_events import read_run_log
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.own_model_check import declare_check, record_check
from areneon_ml.loop.pair_identity import pair_identity
from areneon_ml.loop.play import NodePlayer, PlayRequest

from tests.ml.learner.support import edited_config
from tests.ml.loop.support import FakePlayer, make_loop

REPO = Path(__file__).resolve().parents[3]
RULE = {
    "max_refused_block_ppm": 10_000,
    "check_2": {
        "min_generation": 1,
        "deadline_generation": 50,
        "min_steps": 1,
        "min_class_steps": 0,
        "max_extra_steps": 0,
        "max_differences": 0,
    },
    "battle_ranges": {"check_2": {"first": 400_000, "last": 899_999}},
}


@dataclass
class Setup:
    directory: Path
    node: str
    ledger: dict[str, Any]
    admission_hash: str
    #: What generation 1, 2, ... played with, as the play script reports it.
    entities: list[list[str]]

    @property
    def run(self) -> Path:
        return self.directory / "run"


class Player(FakePlayer):
    """Plays natively where the standing it is handed says so, and asks Node for a revocation."""

    def __init__(self, setup: Setup, config: Any) -> None:
        super().__init__(config=config)
        self.setup = setup
        self.revocation = NodePlayer(
            repo=REPO,
            node=setup.node,
            worker_python=sys.executable,
            run_dir=setup.run,
            config_path=setup.run / layout.CONFIG,
            engine_data=setup.run,
            encoder_version="",
        ).revocation

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        native = request.native
        assert native is not None
        shutil.copy(native.state_path, self.setup.directory / f"state-{request.generation}.json")
        events = json.loads(native.state_path.read_text())["events"]
        modes = [event["backend_mode"] for event in events if event["kind"] == "mode"]
        here = not modes or modes[-1] == "native"
        self._report(request, native, 2 if here else 0)

    def _report(self, request: PlayRequest, native: Any, games: int) -> None:
        out = request.out_dir
        league = layout.read_json(out / "league-run.json")
        league["native"] = {
            "native_games": games,
            "routed_games": league["games"] - games,
            "shadow_games": 0,
            "divergences": 0,
            "unadmitted_pair_games": 0,
            "unadmitted_pair_sum": 0,
            "shadow_unadmitted_games": 0,
        }
        layout.write_json(out / "league-run.json", league)
        training_set = layout.read_json(out / "training-set.json")
        training_set["routed_behaviour_policy_id"] = native.routed_policy_id
        layout.write_json(out / "training-set.json", training_set)
        generation = layout.read_json(out / "generation.json")
        generation["training_set_hash"] = sha256_hex(jcs(training_set))
        layout.write_json(out / "generation.json", generation)
        entities = self.setup.entities[request.generation - 1]
        history = {"generation": request.generation, "entities": entities} if games else None
        layout.write_json(
            native.summary_path, {"committed_attempt": 1, "events": [], "history": history}
        )


def start(setup: Setup, generations: int, player: type[Player] = Player) -> None:
    def edit(raw: dict[str, Any]) -> None:
        backend = setup.ledger["backend"]
        raw["generation"]["backends"] = [
            {
                "kind": "battle-native",
                "backend_format": backend["backend_format"],
                "backend_commit": backend["backend_commit"],
                "admission_hash": setup.admission_hash,
                "routing_format": 1,
                "tier": "full",
            }
        ]

    config = edited_config(edit)
    loop = make_loop(setup.run, config, player(setup, config))
    routing = {
        "routing_format": 1,
        "tier": setup.ledger["tier"],
        "experiment_arm": False,
    }
    loop.native = NativeRun(ledger=setup.ledger, routing=routing)
    loop.run(generations)


def find_a_difference(setup: Setup, sample: dict[str, Any]) -> None:
    """The campaign's file: the sample's differences, for this run's own engine and model."""
    identity = pair_identity(setup.run, 2, None)
    record = layout.read_json(layout.generation_dir(setup.run, 2) / "records" / "battle.json")
    simulator = record["simulators"][0]
    sample["engine"] = {
        "backend_commit": simulator["backend_commit"],
        "backend_format": simulator["backend_format"],
        "admission_hash": simulator["admission_hash"],
        "showdown_commit": record["manifest"]["showdown_commit"],
    }
    sample["checkpoint"] = {
        "generation": 2,
        **identity["checkpoints"],
        **{key: identity[key] for key in ("policy_id", "run_config_hash", "encoder_version")},
    }
    sample["sheet_blocks"] = {"read": 0, "refused": 0}
    sample["corpus"]["rule_hash"] = sha256_hex(jcs(RULE))
    corpus = sample["corpus"]
    corpus["campaign_seed"] = fresh_seed(simulator["backend_commit"], simulator["backend_format"])
    declare_check(
        setup.run,
        2,
        (corpus["first_index"], corpus["declared_last_index"]),
        campaign_commit=corpus["campaign_commit"],
        team_dataset_hash=corpus["team_dataset_hash"],
    )
    path = setup.directory / "result.json"
    path.write_text(native_check_result_text(sample), encoding="utf-8")
    record_check(setup.run, path)


def stdin_setup() -> tuple[dict[str, Any], Setup]:
    """What the test asks, on standard input."""
    asked = json.loads(sys.stdin.read())
    own_model_check.load_native_check_rule = lambda: RULE  # the numbers are not under test
    setup = Setup(
        Path(asked["directory"]),
        asked["node"],
        asked["ledger"],
        asked["admission_hash"],
        asked["entities"],
    )
    return asked, setup


def main() -> None:
    asked, setup = stdin_setup()
    start(setup, 2)
    if "result" not in asked:  # only the run is wanted: two native generations, nothing checked
        return
    find_a_difference(setup, asked["result"])
    start(setup, 4)
    leagues = [
        layout.read_json(layout.generation_dir(setup.run, g) / "league-run.json")
        for g in range(1, 5)
    ]
    print(
        json.dumps(
            {
                "events": read_run_log(setup.run),
                "delta": layout.read_json(setup.run / "native" / "ledger-delta.json"),
                "native_games": [league["native"]["native_games"] for league in leagues],
                "states": [
                    layout.read_json(setup.directory / f"state-{g}.json") for g in range(1, 5)
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
