"""The study of the opponent sheet's predictor on a rented machine without a GPU (standard library only).

`notebooks/sheet-study.ipynb` clones the repository at a pinned commit and imports this module before anything of the
project is installed. It runs two measurements:

* quality: how well each closed-game sheet source predicts the real sheet, and the `k` values that follow
  (`packages/team-dataset/scripts/sheet-quality.ts`). It does not depend on the machine;
* cost: what the belief costs per request and in the load phase (`packages/team-dataset/scripts/sheet-cost.ts`), on
  games this module has the training loop play first. It is a figure of this machine.

The plan and the rule of the cost's verdict are `PLAN` and `verdict`: they are fixed here, before a run. Synthetic data
only; the tiny network that plays the games is made here and deleted at the end.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts import native_profile as base
from scripts import speed_test as st

FORMAT = "sheet-study/1"
BASE_CONFIG = "config/training/public-gpu16.json"
#: The smallest machine it runs on. The cost is measured on one thread.
LIMITS = st.Limits(vcpus=2, ram_gib=11, disk_gib=15)
#: The install steps this study needs of `native_profile.setup_steps`, by the start of their names.
WANTED_STEPS = (
    "the package index",
    "system packages",
    "pnpm through corepack",
    "uv",
    "the shipped Python closure",
    "node packages",
    "the pinned Showdown build",
)
#: A tiny network: the games only have to exist, and the cost is of the belief, not of the network.
TINY = {"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64}
#: The whole study. `blocks` generations are played and measured one by one; half of each one's self-play games are closed.
PLAN: Mapping[str, int] = {
    "quality_games": 200,
    "blocks": 3,
    "games": 64,
    "repeats": 3,
    "closed_share_ppm": 500_000,
}
SMOKE_PLAN: Mapping[str, int] = {
    **PLAN,
    "quality_games": 2,
    "blocks": 1,
    "games": 4,
    "repeats": 1,
}
#: The declared caps: the slowest 1% of requests, and the extra time of the load phase.
MAX_P99_MS = 200
MAX_EXTRA_LOAD_PCT = 25
#: The load phase the verdict reads: `saved` (the blocks the games saved, as a run loads) or `rebuilt` (every block built again).
JUDGED_LOAD = "saved"
HIGH_STEAL_PERMILLE = 20


def check_machine(machine: Mapping[str, Any], limits: st.Limits = LIMITS) -> None:
    """Refuses a machine under the limits, naming every one it misses."""
    missing = [
        f"{what}: this runtime has {machine[key]}, the study needs at least {need}"
        for what, key, need in (
            ("vCPUs", "vcpus", limits.vcpus),
            ("memory (GiB)", "ram_gib", limits.ram_gib),
            ("free disk (GiB)", "disk_free_gib", limits.disk_gib),
        )
        if machine[key] < need
    ]
    if missing:
        raise base.Refused(
            "; ".join(missing)
            + ". Pick a CPU runtime with high RAM (Runtime > Change runtime type)."
        )


def results_root(mount: Callable[[], Path] | None, local: Path) -> Path:
    """The mounted Drive when the owner allows it, else the runtime's own disk (lost when the runtime ends)."""
    if mount is not None:
        try:
            return mount() / "areneon-sheet-study"
        except Exception as exc:  # every refusal of the mount has the same answer
            print(f"Drive is not available ({type(exc).__name__}): results stay on this runtime")
    return local


def install_steps(root: Path, repo: str, node_bin: Path) -> list[base.Step]:
    """The part of the shared install that needs no GPU, no native module and no ledger."""
    config = st.read_json(root / st.CONFIG)
    steps = base.setup_steps(
        root,
        repo=repo,
        commit=st.MODULE_COMMIT,
        cuda="cpu",
        requirements=(),
        torch=base.torch_requirement(root),
        admission12=config["generation"]["backends"][0]["admission_hash"][:12],
        node_bin=node_bin,
    )
    wanted = [step for step in steps if step.name.startswith(WANTED_STEPS)]
    if len(wanted) != len(WANTED_STEPS):
        raise base.Refused("the shared install no longer has the steps this study needs")
    return wanted


def install(root: Path, repo: str, run: Callable[[base.Step], str] = base.run_step) -> Path:
    """Installs what the study needs and fetches the team dataset; returns Node's directory. A rerun on the same runtime skips it."""
    marker = root / ".tmp/sheet-study-installed"
    if marker.is_file():
        print("already installed on this runtime")
        return Path(marker.read_text())
    node_bin = base.install_node(root, root / ".tmp/node", base.shell)
    base.execute(install_steps(root, repo, node_bin), run)
    base.fetch_dataset(root / ".tmp/datasets", repo)
    marker.write_text(str(node_bin))
    return node_bin


def tarball(root: Path, repo: str) -> Path:
    """The dataset's own tarball, which the quality command checks and unpacks itself."""
    path = root / ".tmp" / base.DATASET_ASSET
    if not path.is_file():
        url = f"{base.GITHUB}/{repo}/releases/download/{base.DATASET_TAG}/{base.DATASET_ASSET}"
        path.write_bytes(base.read_url(url, 1 << 30))
    return path


def node_env(node_bin: Path) -> dict[str, str]:
    return {**os.environ, "PATH": f"{node_bin}:{os.environ.get('PATH', '')}"}


def last_json(argv: Sequence[str], root: Path, node_bin: Path) -> dict[str, Any]:
    """Runs a command that prints one JSON document on its standard output, and reads it."""
    done = subprocess.run(
        list(argv), cwd=root, env=node_env(node_bin), check=True, stdout=subprocess.PIPE, text=True
    )
    value: dict[str, Any] = json.loads(done.stdout)
    return value


def check_quality(found: Mapping[str, Any]) -> None:
    """Refuses a quality report that measured nothing: every point of the game must have been reached."""
    if not found["points"] or min(found["points"].values()) < 1:
        raise base.Refused("the quality was measured on no decision at some point of the game")


def check_cost(found: Mapping[str, Any], features_hash: str) -> None:
    """Refuses a cost that says nothing: another belief, a regime with no decision, an empty load, or a belief that mostly refused
    (such a guess costs little, so it would make the gate look passed)."""
    if found["belief_features_hash"] != features_hash:
        raise base.Refused("the cost was measured on another belief than the quality")
    requests = found["requests"]
    if min(requests["open"]["n"], requests["closed"]["n"], found["load"]["examples"]) < 1:
        raise base.Refused("the cost was measured on no decision in one of the two kinds of game")
    if 100 * found["refused"] > requests["all"]["n"]:
        raise base.Refused(
            "the belief refused more than 1% of the decisions the cost was measured on"
        )


def quality_argv(archive: Path, games: int) -> list[str]:
    return [
        "node",
        "packages/team-dataset/scripts/sheet-quality.ts",
        "--games",
        str(games),
        "--dataset-tarball",
        str(archive),
        "--dataset-sha256",
        base.DATASET_TARBALL_SHA256,
    ]


def run_config(root: Path, features_hash: str, plan: Mapping[str, int]) -> dict[str, Any]:
    """The public training config on the live format with a tiny network on the CPU, playing half its games with closed sheets."""
    config = st.read_json(root / BASE_CONFIG)
    regulation = st.read_json(root / base.ACTIVE_REGULATION)
    config["lineage_id"] = "sheet-study"
    config["format_id"] = regulation["format_id"]
    config["seeds"]["run_key"] = "colab-sheet-study"
    config["model"].update(TINY)
    config["model"]["encoder"]["options"] = {
        "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": features_hash}
    }
    config["sheet_regimes"] = {
        "open_format": regulation["open_format_id"],
        "closed_share_ppm": plan["closed_share_ppm"],
        "open_only_generations": 0,
        "closed_sheet_source": "belief",
    }
    config["generation"]["games"] = plan["games"]
    for entry in config["generation"]["baseline_games"]:
        entry["games"] = max(1, plan["games"] // 16)
    config["learner"]["device"] = "cpu"
    config["team_dataset"] = {
        "path": ".tmp/datasets/train-md-v1",
        "dataset_hash": base.DATASET_HASH,
    }
    return config


def play_step(root: Path, run_dir: Path, node_bin: Path, generations: int) -> base.Step:
    """Has the training loop play (and commit) generations up to this number; a rerun goes on after the last finished one."""
    python = str(root / ".venv/bin/python")
    argv = (
        python,
        "-m",
        "areneon_ml.loop",
        "run",
        "--config",
        str(run_dir.with_suffix(".json")),
        "--run-dir",
        str(run_dir),
        "--engine-data",
        str(base.engine_data(root)),
        "--generations",
        str(generations),
        "--worker-python",
        python,
        "--node",
        "node",
    )
    env = {"PATH": node_env(node_bin)["PATH"]}
    return base.Step(f"the games of block {generations}", argv, str(root), env)


def cost_argv(run_dir: Path, generation: int, plan: Mapping[str, int]) -> list[str]:
    # Every Episode of the generation: the two baselines add one seat each, so this is above the count.
    return [
        "node",
        "packages/team-dataset/scripts/sheet-cost.ts",
        "--run-dir",
        str(run_dir),
        "--generation",
        str(generation),
        "--episodes",
        str(4 * plan["games"]),
        "--repeats",
        str(plan["repeats"]),
    ]


def measure_cost(  # noqa: PLR0913, PLR0917
    root: Path,
    store: st.Store,
    run_dir: Path,
    features_hash: str,
    plan: Mapping[str, int],
    node_bin: Path,
    host: str,
    *,
    play: Callable[[base.Step], str] = base.run_step,
    ask: Callable[[Sequence[str], Path, Path], dict[str, Any]] = last_json,
    stat: Callable[[], str] = lambda: Path("/proc/stat").read_text(),
) -> None:
    """Plays and measures the blocks that are not saved yet, saving each one when it finishes."""
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    config = run_config(root, features_hash, plan)
    run_dir.with_suffix(".json").write_text(json.dumps(config, indent=1))
    for block in range(1, plan["blocks"] + 1):
        if store.load(f"cost-{block}") is not None:
            print(f"block {block}: already finished")
            continue
        play(play_step(root, run_dir, node_bin, block))
        stolen, total = st.cpu_ticks(stat())
        found = ask(cost_argv(run_dir, block, plan), root, node_bin)
        stolen_after, total_after = st.cpu_ticks(stat())
        steal = 1000 * (stolen_after - stolen) // max(1, total_after - total)
        check_cost(found, features_hash)
        store.save(f"cost-{block}", {**found, "host": host, "steal_permille": steal})
        p99 = found["requests"]["all"]["p99_ms"]
        load = found["load"]
        print(
            f"block {block}: p99 {p99:.1f} ms, load phase {load['saved']['extra_pct']:+}% with saved blocks, "
            f"{load['rebuilt']['extra_pct']:+}% with every block rebuilt"
        )


def verdict(blocks: Sequence[Mapping[str, Any]], planned: int) -> dict[str, Any]:
    """The rule, fixed before a run: the gate passes when EVERY planned block is within both caps, the load phase timed as a run
    loads (`JUDGED_LOAD`). The other way is always reported beside it. An unfinished study has no verdict."""
    if len(blocks) < planned:
        return {"finished": False, "blocks": len(blocks), "planned": planned}
    p99 = max(block["requests"]["all"]["p99_ms"] for block in blocks)
    extra = {
        way: max(block["load"][way]["extra_pct"] for block in blocks)
        for way in ("saved", "rebuilt")
    }
    return {
        "finished": True,
        "passed": p99 <= MAX_P99_MS and extra[JUDGED_LOAD] <= MAX_EXTRA_LOAD_PCT,
        "judged_load": JUDGED_LOAD,
        "highest_p99_ms": round(p99, 2),
        "highest_extra_load_pct": extra,
        "caps": {"p99_ms": MAX_P99_MS, "extra_load_pct": MAX_EXTRA_LOAD_PCT},
    }


def summarise(store: st.Store, plan: Mapping[str, int], commit: str) -> dict[str, Any]:
    """The one JSON of the study, from what is saved."""
    quality = store.load("quality") or {}
    blocks = [b for n in range(1, plan["blocks"] + 1) if (b := store.load(f"cost-{n}")) is not None]
    notes = ["The cost is of the TypeScript belief on this machine, not of the native one."]
    if len({block["host"] for block in blocks}) > 1:
        notes.append("The cost blocks come from more than one machine.")
    notes += [
        f"WARNING: other users of this machine took {block['steal_permille'] / 10:.1f}% of its processor time during a cost block."
        for block in blocks
        if block["steal_permille"] >= HIGH_STEAL_PERMILLE
    ]
    kept = ("chosen_k", "identity", "set", "points", "refusals", "no_truth", "rule_failures")
    return {
        "format": FORMAT,
        "commit": commit,
        "plan": dict(plan),
        "quality": {key: quality[key] for key in kept if key in quality},
        "cost": {"verdict": verdict(blocks, plan["blocks"]), "blocks": blocks},
        "machines": [store.load(name) for name in store.names("machine-")],
        "notes": notes,
    }
