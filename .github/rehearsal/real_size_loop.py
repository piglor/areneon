"""Throwaway: the training step of the speed test at its real size, without a GPU.

    python3 real_size_loop.py CHECKOUT COMMIT MODULE PROFILE

1. Generation 1 with the real network. The games come from the run key and the first weights from
   the seeds, so they are nearly those of the GPU run; the
   CPU rounds differently, so single games may differ). It ends when the learner would start.
2. Both generations with a tiny network, trained and committed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
commit, module, profile = sys.argv[2:5]
os.chdir(root)
sys.path.insert(0, str(root))


from scripts import speed_test as st  # noqa: E402

st.NATIVE_PROFILE = profile
st.fetch_commit(root, module)
pins = st.check_pins(root, commit, module)
installed = st.install(root, repo="piglor/areneon", index="cpu", pins=pins)
os.environ["PATH"] = f"{installed.node_bin}:{os.environ['PATH']}"
config = st.with_sheet_source(root, st.read_json(root / st.CONFIG), installed.node_bin)
config["learner"]["device"] = "cpu"
plan = st.read_json(root / st.PLAN)
out = Path(os.environ["OUT"])
answers: dict[str, object] = {}


def play(name: str) -> None:
    made = json.loads(json.dumps(config))
    if name == "tiny":
        made["model"].update({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64})
    stage = st.make_stage(root, name, made, plan, installed, cpu=True)
    step = st.checkpoint_step(stage)
    argv = list(step.argv)
    if name == "real":
        at = argv.index("-m")
        argv[at : at + 2] = [str(Path(__file__).with_name("loop_until_trained.py"))]
        argv[argv.index("--generations") + 1] = "1"
    log = out / f"{name}.log"
    env = {
        **os.environ,
        **step.env,
        st.PHASE_LOG_ENV: str(out / f"{name}-phases.jsonl"),
        "MEASURED": str(out / "measured.json"),
    }
    began = time.monotonic()
    with log.open("w") as handle:
        done = subprocess.run(
            argv, cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False
        )
    text = log.read_text(errors="replace")
    print(text[-6000:], flush=True)
    answers[name] = {
        "exit": done.returncode,
        "minutes": round((time.monotonic() - began) / 60, 1),
        "last": text.strip().splitlines()[-1][:600] if text.strip() else "",
    }
    print("ANSWER", name, json.dumps(answers[name]), flush=True)
    (out / "answers.json").write_text(json.dumps(answers, indent=1))


play("real")
play("tiny")
