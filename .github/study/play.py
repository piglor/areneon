# ruff: noqa
"""THROWAWAY (study branch only): two generations of real M-D games through the training loop (tiny network, no GPU), then measure.py on them."""

import dataclasses, json, subprocess, sys
from pathlib import Path

cells = [
    "".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"
]
ns = {"__name__": "__main__"}
for i, text in enumerate(cells[:3]):
    exec(compile(text, f"cell {i + 1}", "exec"), ns)
    if i == 0:
        ns["SMOKE_ONLY"], ns["USE_DRIVE"] = True, False
assert not ns["failures"], ns["failures"]
st, np, root = ns["st"], ns["np"], ns["root"]
import shutil

for part in (
    "ml/areneon_ml",
    "packages/schema/python/areneon_contracts",
    "packages/schema/contracts",
):
    shutil.copytree(Path(__file__).parents[2] / part, root / part, dirs_exist_ok=True)
shutil.copy(
    Path(__file__).parents[2] / "scripts/learner_path_check.py",
    root / "scripts/learner_path_check.py",
)
config = st.smoke_config(ns["config"], cpu=True)
config["generation"]["games"] = 256
for entry in config["generation"]["baseline_games"]:
    entry["games"] = 64
stage = st.make_stage(root, "study", config, st.smoke_plan(ns["plan"]), ns["installed"], cpu=True)
step = st.checkpoint_step(stage)
log = root / ".tmp/phases.jsonl"
np.run_step(
    dataclasses.replace(
        step,
        argv=(*step.argv, "--no-memory-guard", "--early-load-workers", "2"),
        env={**step.env, st.PHASE_LOG_ENV: str(log)},
    )
)
found = sorted({p.parent for p in stage.ctx.run_dir.rglob("stream.jsonl")})
print("GENERATIONS", [p.name for p in found], flush=True)
for line in log.read_text().splitlines():
    row = json.loads(line)
    if row["wall_ms"] >= 500:
        print("PHASE", row["process"], row["phase"], round(row["wall_ms"] / 1000, 1))
for path in sorted((stage.ctx.run_dir / "metrics").glob("g*.json")):
    row = json.loads(path.read_text())
    print(
        "METRICS",
        path.name,
        json.dumps({k: row.get(k) for k in ("phase_ms", "early_load", "learner_passes")}),
    )
real = root / ".tmp/study-config.json"
real.write_text(json.dumps(ns["config"]))
engine = next(root.glob("fixtures/showdown/gen9championsvgc2026regmd/engine-data-2.json"))
env = {
    "PYTHONPATH": f"{root}/ml:{root}/packages/schema/python:{root}",
    "PATH": "/usr/bin:/bin",
    "HOME": "/root",
}
sys.stdout.flush()
sys.exit(
    subprocess.run(
        [
            str(root / ".tmp/gpu-venv/bin/python"),
            str(Path(__file__).with_name("agree.py")),
            str(real),
            str(engine),
            *map(str, found),
        ],
        cwd=root,
        env=env,
    ).returncode
)
