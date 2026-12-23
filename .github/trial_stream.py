# ruff: noqa
"""THROWAWAY (trial branch only): the native arm of two commits in turn on one machine, on the same seeds.

    python3 trial_stream.py NOTEBOOK COMMIT MODULE BEFORE BEFORE_WORKER     (in an empty directory, as root)

It installs COMMIT with the notebook's first three code cells, makes weights with the smoke's tiny network, then plays the same
generations before, after, after, before. `before` has the packages/*/src of commit BEFORE and its worker binary. It prints the
phase times, the CPU, the peak memory, and the SHA-256 of every file of every generation.
"""

import dataclasses, hashlib, json, os, pathlib, shutil, subprocess, sys, threading, time

T0 = time.monotonic()
notebook, commit, module, before, before_worker = sys.argv[1:]
cells = [c for c in json.load(open(notebook))["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}
for i, cell in enumerate(cells[:3]):
    text = "".join(cell["source"])
    if i == 1:
        old = "absent = [why for why in map(problem_of, downloads()) if why]"
        assert old in text
        text = text.replace(old, "absent = []")
    exec(compile(text, f"cell {i + 1}", "exec"), ns)
    if i == 0:
        ns |= {"SMOKE_ONLY": True, "USE_DRIVE": False, "COMMIT": commit, "MODULE": module}
assert not ns["failures"], ns["failures"]
st, np, root = ns["st"], ns["np"], ns["root"]

config = st.smoke_config(ns["config"], cpu=True)
config["generation"]["games"] = 256
for entry in config["generation"]["baseline_games"]:
    entry["games"] = 64
config["seeds"]["run_key"] = "trial-stream-384"
stage = st.make_stage(root, "stream", config, st.smoke_plan(ns["plan"]), ns["installed"], cpu=True)
# the guard's estimate is that of a real network on a GPU; this one is tiny, on the CPU of a machine that is thrown away
training = st.train(
    stage,
    4,
    lambda step: np.run_step(dataclasses.replace(step, argv=(*step.argv, "--no-memory-guard"))),
)
print("TRAINING", json.dumps(training), flush=True)
print("weights ready after", round((time.monotonic() - T0) / 60, 1), "minutes", flush=True)

worker = root / ".tmp/loop-py/bin/areneon-wave-worker"
after_worker = root / ".tmp/after-worker"
shutil.copy2(worker, after_worker)
git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True)
git("fetch", "-q", "--depth", "1", "origin", before, module)


def use(side):
    paths = ["packages/team-dataset/src", "packages/showdown-bridge/src"]
    git("checkout", "-q", {"before": before, "after": module, "stats": commit}[side], "--", *paths)
    worker.unlink()
    shutil.copy2(before_worker if side == "before" else after_worker, worker)
    worker.chmod(0o755)
    print("SIDE", side, hashlib.sha256(worker.read_bytes()).hexdigest()[:12], flush=True)


kept, files = {}, {}
remove = shutil.rmtree


def keep(path, *a, **k):
    work = pathlib.Path(path)
    for f in sorted(work.glob("play/summary-g*.json")):
        kept[f.name] = json.loads(f.read_text())
    for f in sorted(work.glob("play/g*/**/*")):
        if f.is_file():
            files[str(f.relative_to(work / "play"))] = hashlib.sha256(f.read_bytes()).hexdigest()
    remove(path, *a, **k)


class Memory:
    """The highest VmHWM of the play process and the sum of the workers'."""

    def __init__(self):
        self.peak, self.stop = {}, False
        self.thread = threading.Thread(target=self.loop)
        self.thread.start()

    def loop(self):
        while not self.stop:
            for p in pathlib.Path("/proc").iterdir():
                try:
                    line = (p / "cmdline").read_bytes()
                    kind = (
                        "play"
                        if b"play-generation" in line
                        else "worker"
                        if b"areneon-wave-worker" in line.split(b"\0")[0]
                        else None
                    )
                    if kind:
                        hwm = [
                            x
                            for x in (p / "status").read_text().splitlines()
                            if x.startswith("VmHWM")
                        ]
                        self.peak[(kind, p.name)] = int(hwm[0].split()[1]) // 1024
                except (OSError, IndexError):
                    continue
            time.sleep(1)

    def end(self):
        self.stop = True
        self.thread.join()
        out = {}
        for (kind, _), mib in self.peak.items():
            out.setdefault(kind, []).append(mib)
        return out


def play(name, side):
    use(side)
    kept.clear(), files.clear()
    memory = Memory()
    st.shutil.rmtree = keep
    try:
        done = st.run_arm(stage, 1, st.NATIVE, name=name)
    finally:
        st.shutil.rmtree = remove
        peak = memory.end()
    if "void" in done:
        print(name, "VOID", done["void"], done.get("tail", ""), flush=True)
        return None, {}
    gens = done["record"]["generations"]
    out = {
        "run": name,
        "generations": [
            {
                k: g[k]
                for k in (
                    "games",
                    "decisions",
                    "cpu_ms",
                    "wall_ms",
                    "native_games",
                    "shadow_diffs",
                    "audit_checked",
                    "audit_sheet_ms",
                )
            }
            for g in gens
        ],
        "phases": done["phases"],
        "bad_phase_lines": done["bad_phase_lines"],
        "peak_mib": peak,
        "steal_permille": done["steal_permille"],
        "minute": round((time.monotonic() - T0) / 60, 1),
    }
    print("RUN", json.dumps(out), flush=True)
    return out, dict(files)


runs = [
    play("before-a", "before"),
    play("after-a", "after"),
    play("after-b", "after"),
    play("before-b", "before"),
]
assert all(found for _, found in runs), "a run was void"
reference = runs[0][1]
print("FILES", len(reference), "in", sorted({name.split("/")[1] for name in reference}))
bad = 0
for out, found in runs[1:]:
    differ = sorted(n for n in reference.keys() | found.keys() if reference.get(n) != found.get(n))
    bad += len(differ)
    print(
        "COMPARED",
        out["run"],
        "with before-a:",
        len(found),
        "files,",
        len(differ),
        "differ",
        differ[:12],
        flush=True,
    )
stats = root / ".tmp/trial-stats"
stats.mkdir()
os.environ["TRIAL_STATS"] = str(stats)
os.environ["NODE_OPTIONS"] = f"--cpu-prof --cpu-prof-dir={stats}"
_, found = play("stats", "stats")
print("STATS same files:", found == reference)
for f in sorted(stats.glob("*.json")):
    print("SHEET_THREAD", f.name, f.read_text())
for f in sorted(stats.glob("*.cpuprofile"), key=lambda f: -f.stat().st_size)[:4]:
    profile = json.loads(f.read_text())
    nodes = {n["id"]: n for n in profile["nodes"]}
    own = {}
    for node, dt in zip(profile["samples"], profile["timeDeltas"]):
        own[node] = own.get(node, 0) + dt / 1000
    parent = {c: n["id"] for n in profile["nodes"] for c in n.get("children", [])}
    name = lambda n: (
        n["callFrame"]["functionName"]
        + " "
        + n["callFrame"]["url"].rsplit("/", 1)[-1]
        + ":"
        + str(n["callFrame"]["lineNumber"])
    )
    whole = {}
    for node, ms in own.items():
        seen, at = set(), node
        while at is not None:
            seen.add(name(nodes[at]))
            at = parent.get(at)
        for n in seen:
            whole[n] = whole.get(n, 0) + ms
    top = sorted(whole.items(), key=lambda kv: -kv[1])[:90]
    print("INCLUSIVE", f.name, json.dumps({k: round(v) for k, v in top}), flush=True)
print("ALL", json.dumps([out for out, _ in runs]))
sys.exit(1 if bad else 0)
