# ruff: noqa
"""THROWAWAY (trial branch only): the native arm with 2 and with 4 writers in turn on one machine, and where the CPU goes.

    python3 trial_writers.py NOTEBOOK     (in an empty directory, as root)

It runs the notebook's first three code cells (parameters, checks, install), makes weights for a 384-game config with the smoke's
tiny network, plays native 2, 4, 4, 2 and Showdown once on the same games, then one native run under Node's CPU profiler.
"""

import json, os, pathlib, shutil, sys, threading, time

T0 = time.monotonic()
cells = [c for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}
for i, cell in enumerate(cells[:3]):
    exec(compile("".join(cell["source"]), f"cell {i + 1}", "exec"), ns)
    if i == 0:
        ns |= {"SMOKE_ONLY": True, "USE_DRIVE": False}
assert not ns["failures"], ns["failures"]
st, np, root = ns["st"], ns["np"], ns["root"]

config = st.smoke_config(ns["config"], cpu=True)
config["generation"]["games"] = 256
for entry in config["generation"]["baseline_games"]:
    entry["games"] = 64
config["seeds"]["run_key"] = "trial-writers-384"
stage = st.make_stage(root, "writers", config, st.smoke_plan(ns["plan"]), ns["installed"], cpu=True)
os.environ["TRIAL_WRITERS"] = "4"
np.run_step(st.checkpoint_step(stage, 4))
print("weights ready after", round((time.monotonic() - T0) / 60, 1), "minutes", flush=True)

HZ = os.sysconf("SC_CLK_TCK")


class Threads:
    """CPU of the play process by thread name, at the end of the first generation and at the end."""

    def __init__(self, work):
        self.work, self.last, self.cold, self.stop = work, {}, None, False
        self.thread = threading.Thread(target=self.loop)
        self.thread.start()

    def read(self):
        for p in pathlib.Path("/proc").iterdir():
            try:
                if not p.name.isdigit() or b"play-generation" not in (p / "cmdline").read_bytes():
                    continue
                for t in (p / "task").iterdir():
                    comm, _, _, ticks = np.parse_stat((t / "stat").read_text())
                    self.last[(p.name, t.name)] = (comm, ticks * 1000 / HZ)
            except (OSError, TypeError):
                continue

    def total(self):
        out = {}
        for comm, ms in self.last.values():
            out[comm] = out.get(comm, 0) + ms
        return out

    def loop(self):
        while not self.stop:
            self.read()
            done = sorted(self.work.glob("play/g*/league-run.json"))
            if self.cold is None and done:
                self.cold = self.total()
            time.sleep(1)

    def warm(self):
        self.stop = True
        self.thread.join()
        cold = self.cold or {}
        return {k: v - cold.get(k, 0) for k, v in self.total().items()}


kept = {}
remove = shutil.rmtree


def keep_summaries(path, *a, **k):
    for f in sorted(pathlib.Path(path).glob("play/summary-g*.json")):
        kept[f.name] = json.loads(f.read_text())
    remove(path, *a, **k)


def play(name, arm, writers):
    os.environ["TRIAL_WRITERS"] = str(writers)
    kept.clear()
    watch = Threads(stage.ctx.out / "work" / name)
    st.shutil.rmtree = keep_summaries
    try:
        done = st.run_arm(stage, 1, arm, name=name)
    finally:
        st.shutil.rmtree = remove
        threads = watch.warm()
    if "void" in done:
        print(name, "VOID", done["void"], done.get("tail", ""), flush=True)
        return None
    record = done["record"]
    warm = record["generations"][1]
    n = warm["decisions"]
    per = lambda table: {
        k: round(v / n, 2) for k, v in sorted(table.items(), key=lambda kv: -kv[1]) if v / n >= 0.01
    }
    summary = kept[max(kept)] if kept else {}
    stages = summary.get("wave", {}).get("stages", {})
    out = {
        "run": name,
        "arm": arm,
        "writers": writers if arm == st.NATIVE else None,
        "games": warm["games"],
        "decisions": n,
        "cpu_ms_per_decision": round(warm["cpu_ms"] / n, 2),
        "wall_ms_per_decision": round(warm["wall_ms"] / n, 2),
        "cold": [record["generations"][0]["cpu_ms"], record["generations"][0]["wall_ms"]],
        "roles": per({r["role"]: r["warm_cpu_ms"] for r in record["startup"]["roles"]}),
        "play_threads": per(threads),
        "worker_stages": per({k: v / 1e6 for k, v in stages.items()}),
        "audit_ms": round(warm.get("audit_ms", 0) / n, 2),
        "sheet_ms": round(warm.get("audit_sheet_ms", 0) / n, 2),
        "routed": warm["games"] - warm["native_games"],
        "steal_permille": done["steal_permille"],
        "minute": round((time.monotonic() - T0) / 60, 1),
    }
    print("RUN", json.dumps(out), flush=True)
    return out


runs = [
    play("w2-a", st.NATIVE, 2),
    play("w4-a", st.NATIVE, 4),
    play("w4-b", st.NATIVE, 4),
    play("w2-b", st.NATIVE, 2),
]
runs.append(play("showdown", st.SHOWDOWN, 2))
if time.monotonic() - T0 < 85 * 60:
    profiles = root / ".tmp/trial-prof"
    profiles.mkdir()
    os.environ["NODE_OPTIONS"] = f"--cpu-prof --cpu-prof-dir={profiles}"
    play("w2-profiled", st.NATIVE, 2)
    for f in sorted(profiles.glob("*.cpuprofile"), key=lambda f: -f.stat().st_size)[:6]:
        found = np.merge_profiles([np.bucket_profile(json.loads(f.read_text()), top=14)], top=14)
        if found["active_ms"] > 5000:
            print("PROFILE", f.name, json.dumps(found), flush=True)
print("ALL", json.dumps(runs))
