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
    if side != "stats":
        # both sides alike: thread CPU time in place of the clock, and the number of writers from here
        service = root / "packages/team-dataset/src/sheet-service.ts"
        text = service.read_text()
        assert text.count("performance.now()") == 2
        text = text.replace("performance.now()", "threadMs()")
        service.write_text(
            text
            + "\nfunction threadMs(): number { const t = process.threadCpuUsage(); return (t.user + t.system) / 1000; }\n"
        )
        run = root / "packages/team-dataset/src/native-run.ts"
        text = run.read_text()
        assert text.count("state.writers ?? 2") == 1
        run.write_text(text.replace("state.writers ?? 2", "Number(process.env.TRIAL_WRITERS)"))
    worker.unlink()
    shutil.copy2(before_worker if side == "before" else after_worker, worker)
    worker.chmod(0o755)
    print("SIDE", side, hashlib.sha256(worker.read_bytes()).hexdigest()[:12], flush=True)


kept, files, envs = {}, {}, []
remove = shutil.rmtree


def keep(path, *a, **k):
    work = pathlib.Path(path)
    for f in sorted(work.glob("play/summary-g*.json")):
        kept[f.name] = json.loads(f.read_text())
    for f in sorted(work.glob("play/g*/**/*")):
        if f.is_file():
            if f.name == "inference-env.json":
                envs.append([str(f.relative_to(work.parent)), json.loads(f.read_text())["r_inv"]])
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
    warm_facts(out, done)
    print("RUN", json.dumps(out), flush=True)
    return out, dict(files)


def warm_facts(out, done):
    g = done["record"]["generations"][1]
    n = g["decisions"]
    out["per_decision"] = {
        "cpu_ms": round(g["cpu_ms"] / n, 2),
        "wall_ms": round(g["wall_ms"] / n, 2),
        "sheet_thread_cpu_ms": round(g["audit_sheet_ms"] / n, 2),
        "roles": {
            r["role"]: round(r["warm_cpu_ms"] / n, 2) for r in done["record"]["startup"]["roles"]
        },
    }


HZ = os.sysconf("SC_CLK_TCK")


class Threads:
    """The CPU of every thread of the play process by name, read once a second."""

    def __init__(self):
        self.last, self.stop = {}, False
        self.thread = threading.Thread(target=self.loop)
        self.thread.start()

    def loop(self):
        while not self.stop:
            for p in pathlib.Path("/proc").iterdir():
                try:
                    if (
                        not p.name.isdigit()
                        or b"play-generation" not in (p / "cmdline").read_bytes()
                    ):
                        continue
                    for t in (p / "task").iterdir():
                        comm, _, _, ticks = np.parse_stat((t / "stat").read_text())
                        name = "main" if t.name == p.name else comm
                        self.last[(p.name, t.name)] = (name, ticks * 1000 / HZ)
                except (OSError, TypeError):
                    continue
            time.sleep(1)

    def end(self, decisions):
        self.stop = True
        self.thread.join()
        groups = {}
        for name, ms in self.last.values():
            groups.setdefault(name, []).append(ms)
        return {
            k: [round(x / decisions, 2) for x in sorted(v, reverse=True)[:4]]
            for k, v in groups.items()
        }


runs = []
for workers, writers in ((1, 1), (3, 2)):
    stage.plan["native_workers"] = workers
    stage.ctx.plan.write_text(json.dumps(stage.plan))
    os.environ["TRIAL_WRITERS"] = str(writers)
    for n, side in enumerate(("before", "after", "after", "before")):
        threads = Threads()
        out, found = play(f"w{workers}-{side}-{n}", side)
        shown = threads.end(sum(g["decisions"] for g in out["generations"]) if out else 1)
        print("THREADS", f"w{workers}-{side}-{n}", json.dumps(shown), flush=True)
        runs.append((out, found))
tasks = root / ".tmp/trial-tasks"
tasks.mkdir()
os.environ["TRIAL_TASKS"] = str(tasks)
play("tasks", "stats")
del os.environ["TRIAL_TASKS"]
assert all(found for _, found in runs), "a run was void"
reference = runs[0][1]
for out, found in runs:
    differ = sorted(n for n in reference.keys() | found.keys() if reference.get(n) != found.get(n))
    print(
        "COMPARED", out["run"], len(found), "files,", len(differ), "differ", differ[:12], flush=True
    )
script = "packages/team-dataset/scripts/trial-rebuild.ts"
node = {**os.environ, **stage.ctx.env}
for variant in ("", "table", "compare", "table,compare", "", "table", "compare", "table,compare"):
    subprocess.run(["node", script, str(tasks), variant], cwd=root, env=node, check=True)
subprocess.run(
    ["node", script, str(tasks), ""], cwd=root, env={**node, "TRIAL_COUNT": "1"}, check=True
)
profiles = root / ".tmp/trial-profile"
argv = ["node", "--cpu-prof", f"--cpu-prof-dir={profiles}", script, str(tasks), "table,compare"]
subprocess.run(argv, cwd=root, env=node, check=True)
profile = json.loads(next(profiles.glob("*.cpuprofile")).read_text())
nodes = {n["id"]: n for n in profile["nodes"]}
parent = {c: n["id"] for n in profile["nodes"] for c in n.get("children", [])}
name = lambda n: (
    n["callFrame"]["functionName"]
    + " "
    + n["callFrame"]["url"].rsplit("/", 1)[-1]
    + ":"
    + str(n["callFrame"]["lineNumber"])
)
whole, own = {}, {}
for node, dt in zip(profile["samples"], profile["timeDeltas"]):
    own[name(nodes[node])] = own.get(name(nodes[node]), 0) + dt / 1000
    seen, at = set(), node
    while at is not None:
        seen.add(name(nodes[at]))
        at = parent.get(at)
    for n in seen:
        whole[n] = whole.get(n, 0) + dt / 1000
for label, table in (("INCLUSIVE", whole), ("SELF", own)):
    print(
        label,
        json.dumps({k: round(v) for k, v in sorted(table.items(), key=lambda kv: -kv[1])[:110]}),
    )
