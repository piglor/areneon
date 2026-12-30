"""The whole of ``pair_campaign`` with the real engines, on a tiny pair and a few battles.

The CI job that builds the native engine runs it, because the Python tests do not have the module.
A tiny network that reads the opponent sheet is trained for one generation. The rule's marks are
replaced by tiny ones in this checkout's rule file, because the tiny pair would pass no real mark,
and put back at the end. ``own_model_campaign`` then plays a few battles of its own range with the
same pair: the run played on Showdown, so its declaration and engine are stood in for.
The command is stopped in the middle of the pair's battles and started
again; then the scripted battles are played and the ledger is built from the files the command
lists. This plays no battle of a real campaign's pair.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.inspector.checkpoint_health import check_run
from areneon_ml.loop import own_model_campaign, pair_campaign
from areneon_ml.loop.native_check_rule import RULE_FILE
from areneon_ml.regulation import engine_data_path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = sys.executable
CAMPAIGN = "packages/team-dataset/scripts/native-campaign.ts"
BATTLES = 32
#: How many battle-network seeds are tried for a generation that the health check does not flag.
SEEDS_TRIED = 8
#: This file as the command itself, on a rule that is not the committed one.
COMMAND = "--pair-campaign"
#: The same for the check with the run's own model.
OWN_COMMAND = "--own-model-campaign"
OWN_FIRST, OWN_BATTLES = 400_000, 4
NATIVE_BATTLE_FORMAT = 1
CONFIG = """
import { readFileSync, writeFileSync } from "node:fs";
import { goldenTeamVocabulary, loadEngine, resolveFormat, activeFormatSample } from "@areneon/showdown-bridge";
import { readerSha256 } from "../public-state/src/index.ts";
import { createBeliefFeatures } from "./src/belief-features.ts";
import { verifiedDatasetHash } from "./src/dataset-hash.ts";
import { DATASETS_DIR, loadFixtureInputs, readFixtureRun, recordedPilot, regenerate, writeFixtures } from "./src/fixtures.ts";
const engine = loadEngine();
const tiny = activeFormatSample(JSON.parse(readFileSync("../../fixtures/contracts/v1/training-run-config/valid/tiny.json", "utf8")));
const format = tiny.format_id;
const path = `${DATASETS_DIR(format)}/fixtures-v1`;
const context = { engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, format).manifest };
const sheet = { feature_set: "opponent-sheet/1", feature_set_hash: createBeliefFeatures(context).features_hash };
const encoder = { ...tiny.model.encoder, options: { opponent_sheet: sheet } };
writeFileSync(process.argv[1], JSON.stringify({ ...tiny, model: { ...tiny.model, encoder }, team_dataset: { path, dataset_hash: verifiedDatasetHash(engine, path, format) } }));
// T2's teams, as for a real pair: a second synthetic dataset, the same sizes under other keys
const inputs = loadFixtureInputs(engine, format);
const second = process.argv[2];
writeFixtures(second, regenerate(inputs, { ...readFixtureRun(path), dataset_id: "eval-v1", generation_key: "11".repeat(32), assignment_key: "22".repeat(32) }, recordedPilot(inputs, path)));
console.log(verifiedDatasetHash(engine, second, format));
"""  # noqa: E501  (a program, as Node reads it)


def call(*command: str, cwd: Path = ROOT) -> str:
    done = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, text=True, check=False)
    if done.returncode != 0:
        print(done.stdout)  # a command says there why it stopped
    done.check_returncode()
    return done.stdout


def tiny_rule() -> dict[str, Any]:
    rule: dict[str, Any] = json.loads(RULE_FILE.read_text(encoding="utf-8"))
    rule["check_1"] |= {
        "min_battles": BATTLES,
        "min_pair_battles": BATTLES // 4,
        "min_pair_steps": 1,
        "min_scripted_steps": 1,
        "min_class_steps": 0,
        "min_pair_class_steps": 0,
    }
    rule["pair_tests"] |= {
        "t2_games": 4,
        "t2_score_lower_bound_above_ppm": 0,
        "t3_steps_per_group": 60,
        "t3_min_distance_ppm": 1,
        "t3_scripted_distance_below_ppm": 1_000_000,
    }
    rule["pair_exception"]["found_ppm"] = 0  # it is below the mark it misses
    rule["check_2"] |= {"min_steps": 1, "min_class_steps": 0}
    return rule


def own_model_command(argv: list[str]) -> int:
    """The check's command on the tiny run, which has no native engine and no declaration."""
    module: Any = own_model_campaign
    run_dir = Path(argv[argv.index("--run-dir") + 1])
    dataset = json.loads((run_dir / "run-config.json").read_text())["team_dataset"]
    host = json.loads(call(argv[argv.index("--node") + 1], CAMPAIGN, "host"))
    backend = {
        "backend_commit": host["fork_commit"],
        "backend_format": NATIVE_BATTLE_FORMAT,
        "admission_hash": "e" * 64,
    }
    declared = {
        "first_index": OWN_FIRST,
        "last_index": OWN_FIRST + OWN_BATTLES - 1,
        "rule_hash": sha256_hex(jcs(json.loads(RULE_FILE.read_text()))),
        "campaign_commit": "9" * 40,
        "campaign_seed": fresh_seed(host["fork_commit"], NATIVE_BATTLE_FORMAT),
        "team_dataset_hash": dataset["dataset_hash"],
    }
    module.checkout_commit = lambda: "9" * 40  # the tiny rule is a changed file
    module.run_facts = lambda _: (backend, dataset)
    module.open_declaration = lambda *_: declared
    return own_model_campaign.main(argv, any_rule=True)


def shard_lines(out: Path) -> int:
    return sum(file.read_text().count("\n") for file in out.glob("shards/shard-*.jsonl"))


def train_without_alarm(
    config: Path, raw: dict[str, Any], run_dir: Path, table: Path, common: tuple[str, ...]
) -> dict[str, Any]:
    """Train the tiny pair on the first battle-network seed whose generation 1 the health check
    (T1) does not flag. A tiny net that has learned one generation can have a value spread under
    the check's floor by the luck of its start, which says nothing about the campaign's code; the
    check itself is the real one and is not loosened."""
    for seed in range(raw["seeds"]["init_battle"], raw["seeds"]["init_battle"] + SEEDS_TRIED):
        raw = raw | {"seeds": raw["seeds"] | {"init_battle": seed}}
        config.write_bytes(jcs(raw) + b"\n")
        shutil.rmtree(run_dir, ignore_errors=True)
        call(PYTHON, "-m", "areneon_ml.loop", "run", "--config", str(config), "--run-dir",
             str(run_dir), "--generations", "1", *common, "--worker-python", PYTHON)  # fmt: skip
        report = check_run(run_dir, 1, engine_data=table)
        if not any(role.alarms for role in report.roles):
            return raw
    raise AssertionError(f"every one of {SEEDS_TRIED} seeds of the tiny pair is flagged by T1")


def main(work: Path) -> int:
    node = shutil.which("node") or "node"
    config, run_dir = work / "config.json", work / "run"
    second = work / "eval-dataset"
    second_hash = call(node, "--input-type=module", "-e", CONFIG, str(config), str(second),
                       cwd=ROOT / "packages/team-dataset").strip()  # fmt: skip
    raw = json.loads(config.read_text())
    table = engine_data_path(raw["format_id"])
    common = ("--engine-data", str(table), "--node", node)
    raw = train_without_alarm(config, raw, run_dir, table, common)
    # T2's teams are named, as for a real pair: the campaign's state then names their dataset too
    teams = ("--eval-dataset-dir", str(second), "--eval-dataset-hash", second_hash)
    command = (PYTHON, str(Path(__file__).resolve()), COMMAND, "--run-dir", str(run_dir),
               "--generation", "1", *common, "--processes", "1", "--python", PYTHON,
               *teams)  # fmt: skip
    out = work / "run.campaign"
    print(call(*command, "--estimate-only"))
    assert not (out / "shards").exists()

    # stopped while the pair's battles are played, as by a machine that is told to end
    first = subprocess.Popen([*command, "--max-hours", "2"], cwd=ROOT)
    while first.poll() is None and shard_lines(out) < 2:
        time.sleep(0.2)
    first.send_signal(signal.SIGTERM)
    assert first.wait() == 3, "stopped, not finished"
    kept = shard_lines(out)
    assert 2 <= kept < BATTLES // 4, "whole battles are kept"
    assert json.loads((out / "files.json").read_text())["state"] == "stopped"

    print(call(*command, "--max-hours", "2"))
    assert shard_lines(out) == BATTLES // 4
    record = json.loads((out / "files.json").read_text())
    listed = record["files"]
    assert record["state"] == "passed"
    state = json.loads((out / "campaign.json").read_text())
    assert state["settings"]["evaluation_dataset_hash"] == second_hash
    assert {"campaign.json", "pair-tests.json"} <= {entry["path"] for entry in listed}

    # the ledger step, from the listed files and scripted battles played with the pair's identity
    host = json.loads(call(node, CAMPAIGN, "host"))
    scripted = work / "scripted"
    scripted.mkdir()
    shared = ("--fork-commit", host["fork_commit"], "--battles", str(BATTLES), "--pool",
              f"dataset:{raw['team_dataset']['path']}", "--pair-identity",
              str(out / "pair-identity.json"), "--pair-tests", str(out / "pair-tests.json"),
              "--native-python", PYTHON)  # fmt: skip
    for k in range(3):
        call(node, CAMPAIGN, "shard", *shared, "--shard", f"{k}/4", "--out", str(scripted / f"{k}"))
    shards = [*sorted(scripted.iterdir()), *sorted(out.glob("shards/*.jsonl"))]
    tests = ",".join(map(str, sorted(out.glob("tests/*.jsonl"))))
    call(node, CAMPAIGN, "ledger", *shared, "--shards", ",".join(map(str, shards)),
         "--pair-campaign", str(out / "files.json"),
         "--pair-tests-health", str(out / "pair-tests.health.json"), "--pair-tests-evaluation",
         str(out / "progress/g000001/progress.json"), "--pair-tests-shards", tests,
         "--out", str(work / "ledger.jsonl"), "--report", str(work / "report.json"))  # fmt: skip
    report = json.loads((work / "report.json").read_text())
    print(json.dumps(report["check_1"]["floors"]))
    assert report["pair_tests_sources"] == {"t1": "checked", "t2": "checked", "t3": "checked"}
    assert report["check_1"]["met"], "every floor of the tiny rule is met"
    assert report["tier"] == "provisional", "a few battles never make the full tier"

    # the check with the run's own model, on the real native engine
    print(call(PYTHON, str(Path(__file__).resolve()), OWN_COMMAND, "--run-dir", str(run_dir),
               "--generation", "1", *common, "--processes", "2", "--python", PYTHON))  # fmt: skip
    own = json.loads((work / f"run.check-{OWN_FIRST}/result.json").read_text())
    assert own["closed"]["battles"] == own["open"]["battles"] == OWN_BATTLES // 2
    assert own["differing_battles"] == 0
    return 0


if __name__ == "__main__":
    if sys.argv[1] == COMMAND:
        sys.exit(pair_campaign.main(sys.argv[2:], any_rule=True))
    if sys.argv[1] == OWN_COMMAND:
        sys.exit(own_model_command(sys.argv[2:]))
    before = RULE_FILE.read_bytes()
    for name in [n for n in os.environ if n.endswith("_TOKEN")]:
        del os.environ[name]
    RULE_FILE.write_bytes(jcs(tiny_rule()) + b"\n")
    try:
        code = main(Path(sys.argv[1]).resolve())
    finally:
        RULE_FILE.write_bytes(before)
    sys.exit(code)
