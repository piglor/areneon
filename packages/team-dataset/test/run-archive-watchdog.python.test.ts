// The push and the pull write files the Python watchdog reads, and the other way round: held together here with the real
// watchdog. It needs the project's Python environment; without it the file is skipped, unless
// ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, readFileSync, renameSync, rmSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type InMemoryObjectStore, ObjectStoreError } from "@areneon/object-store";
import { generationName, jcs, type Json, readRunCampaignFiles, runCampaignFilesBytes } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BUCKET, ENV_TOKEN } from "../../object-store/test/support.ts";
import { indexKey, sha256Of } from "../src/run-archive.ts";
import { isBulkFile } from "../src/run-archive-pull.ts";
import { runArchiveCli, type RunArchiveDeps } from "../src/run-archive-cli.ts";
import { commit, CONFIG_HASH, DATASET_HASH, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, tinyConfig } from "./run-archive-support.ts";

const PYTHON = join(fileURLToPath(new URL("../../../", import.meta.url)), ".venv/bin/python");
const LIMITS = {
  format: "run-limits/1", run_key: RUN_KEY, max_hours: 10, max_generations: 50, calibration_generation: 2, calibration_seconds: 100, calibration_permille: 1300, clip_ppm: 300_000, kl_ppm: 30_000,
  forfeit_ppm: 20_000, collapse_generations: [1], disk_used_permille: 900, max_unpushed_generations: 3, plateau_every: 25, plateau_games: 200, plateau_score_ppm: 520_000, plateau_results: 2,
};
/** A state and a stop written by the watchdog's own code, for a run that was stopped once after an hour. */
const STOPPED = `
import sys, time
from pathlib import Path
from areneon_ml.loop import watchdog
from areneon_ml.loop.left_behind import Started
from areneon_ml.loop.plateau import Plateau
from areneon_ml.loop.run_limits import read_limits
run, limits = Path(sys.argv[1]), read_limits(Path(sys.argv[2]))
judge = watchdog.Judge(run, limits)
folder = watchdog.watch_dir(run)
folder.mkdir(exist_ok=True)
watch = watchdog.Watch(judge, None, Plateau(run, limits, folder, [], [], {}), Started("boot", 2**22 + 1, 1, "mark"), 3600.0)
watch._save()
if sys.argv[3] == "stop":
    watch._record(watchdog.Stop("disk", 1))
    watch._save()
`;
const SILENCE = "import sys, time; from pathlib import Path; from areneon_ml.loop.watchdog import push_silence; print(push_silence(Path(sys.argv[1]), time.time()))";
const NEWEST = `
import sys
from pathlib import Path
from areneon_ml.loop import layout
try:
    print(layout.latest_complete(Path(sys.argv[1])))
except layout.RunDirError as exc:
    print(exc)
`;
const PRUNABLE = "import json, sys; from areneon_ml.loop.layout import prunable; print(json.dumps([p for p in sys.argv[1:] if prunable(p)], separators=(',', ':')))";
/** The campaign command's own end: it cuts torn lines, writes the list and says what to do. The generated Python model reads it as well. */
const FINISH = `
import json, sys
from pathlib import Path
from types import SimpleNamespace
from areneon_contracts.models.v1.run_campaign_files import RunCampaignFiles
from areneon_ml.loop import pair_campaign
out, state, run_key, config_hash, dataset_hash = Path(sys.argv[1]), *sys.argv[2:]
player = SimpleNamespace(out=out, state={"state": state, "used_ms": 1}, say=print)
pair_campaign.finish(player, {"run_key": run_key, "run_config_hash": config_hash, "generation": 40, "dataset_hashes": [dataset_hash]})
RunCampaignFiles.model_validate(json.loads((out / "files.json").read_text()))
`;
/** Prune all but the newest generation, as the watchdog does; prints the bytes freed, or why not. */
const PRUNE = `
import sys
from pathlib import Path
from areneon_ml.loop.prune import PruneError, Pruner
try:
    print(Pruner(Path(sys.argv[1]), 1).step(2, 3))
except PruneError as exc:
    print(exc)
`;

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the archive commands and the real watchdog", () => {
  let root: string;
  let dir: string;
  let store: InMemoryObjectStore;
  beforeEach(() => {
    root = scratchDir();
    dir = makeRun(root, 2);
    store = newStore();
    put(root, "limits.json", JSON.stringify(LIMITS));
  });
  afterEach(() => removeDir(root));

  const python = (code: string, ...args: string[]): string => execFileSync(PYTHON, ["-I", "-c", code, ...args], { encoding: "utf8" }).trim();
  const watchdog = (what: "run" | "stop"): string => python(STOPPED, dir, join(root, "limits.json"), what);
  /** The watchdog's refusals about its own state; what else this host lacks for a real start is left out. */
  const refusals = (runDir: string, ...more: string[]): string[] => {
    const { stderr } = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop.watchdog", "--check-only", "--limits", join(root, "limits.json"), "--config", join(runDir, "run-config.json"), "--run-dir", runDir, "--generations", "3", ...more], { encoding: "utf8" });
    const codes = [...stderr.matchAll(/^watchdog: refused: (\w+):/gm)].map((match) => match[1] as string);
    expect(codes, stderr).not.toEqual([]); // the check itself ran
    return codes.filter((code) => /^(run_stopped|stop_not_accepted|watch_state_\w+|limits_changed)$/.test(code));
  };
  const cli = (argv: string[], change: Partial<RunArchiveDeps> = {}): Promise<number> =>
    runArchiveCli([...argv, "--bucket", BUCKET], {
      env: ENV_TOKEN, openStore: () => store, deleteIsDenied: () => Promise.resolve(true), provenance: () => undefined, sheetConfig: () => "", alive: () => false, syntheticDataset: () => "", syntheticTeams: () => new Set(),
      sleep: () => Promise.reject(new Error("no wait expected")), out: () => undefined, err: () => undefined, ...change,
    });

  it("the watchdog sees whether a push follows the run, and what it fails with", async () => {
    expect(python(SILENCE, dir)).toBe("it is not running");
    const down = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), get: (key: string) => store.get(key), putIfAbsent: () => Promise.reject(new ObjectStoreError("denied")) });
    const seen: string[] = [];
    const sleep = (): Promise<void> => (seen.push(python(SILENCE, dir)), Promise.reject(new Error("enough")));
    expect(await cli(["push", "--run-dir", dir, "--follow", "--until-generation", "9"], { openStore: () => down, sleep })).toBe(1);
    expect(await cli(["push", "--run-dir", dir, "--follow", "--until-generation", "9"], { sleep })).toBe(1);
    expect(seen).toEqual(["it fails: denied", "None"]);
  });

  it("a stop holds on the machine and after a pull, until it is accepted; the state cannot be taken away", async () => {
    watchdog("run");
    expect(refusals(dir)).toEqual([]);
    watchdog("stop");
    expect(await cli(["push", "--run-dir", dir])).toBe(0);
    expect(refusals(dir)).toEqual(["run_stopped"]);
    rmSync(join(`${dir}.watch`, "stop.json"));
    expect(refusals(dir)).toEqual(["stop_not_accepted"]);
    removeDir(`${dir}.watch`);
    expect(refusals(dir, "--never-watched")).toEqual(["watch_state_lost"]); // the push has noted it

    const home = join(root, "home");
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", home])).toBe(0);
    expect(JSON.parse(readFileSync(`${home}.watch/watch.json`, "utf8"))).toMatchObject({ stops: 1, used_seconds: 3600 });
    expect(refusals(home)).toEqual(["run_stopped"]);
    renameSync(`${home}.watch/stop.json`, `${home}.watch/accepted-stop-1.json`);
    expect(refusals(home)).toEqual([]);
    expect(await cli(["claim", "--run-dir", home, "--for", home])).toBe(0);
    expect(await cli(["push", "--run-dir", home])).toBe(0); // stores that it was accepted

    const third = join(root, "third");
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", third])).toBe(0);
    expect(refusals(third)).toEqual([]); // accepted there as well
    removeDir(`${third}.watch`);
    expect(refusals(third, "--never-watched")).toEqual(["watch_state_lost"]); // the pull has noted it
    const look = join(root, "look");
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", look, "--read-only"])).toBe(0);
    expect(refusals(look)).toEqual(["watch_state_invalid"]);
  }, 60_000);

  it("prunes only what the push has confirmed, and what is pruned comes back with a pull", async () => {
    commit(dir, 2);
    put(dir, "run-config.json", `${jcs(tinyConfig() as Json)}\n`); // as the driver writes it
    const prune = (): string => python(PRUNE, dir);
    const bulk = (at: string): string[] => [0, 1, 2].map((g) => `generations/${generationName(g)}/stream.jsonl`).filter((path) => existsSync(join(at, path)));
    watchdog("run");
    expect(prune()).toBe("0"); // no push yet
    expect(bulk(dir)).toHaveLength(3);
    expect(await cli(["push", "--run-dir", dir])).toBe(0);
    // An index has gone from the bucket: the push takes its word back, and nothing goes.
    const index = indexKey(RUN_KEY, 1);
    const cut = newStore();
    for (const key of store.keys()) if (key !== index) cut.seed(key, (await store.get(key)) as Uint8Array);
    const state = readFileSync(`${dir}.push/state.json`, "utf8");
    expect(await cli(["push", "--run-dir", dir], { openStore: () => cut })).toBe(1);
    expect(prune()).toBe("0");
    // A confirmed manifest that is not the one here: refused.
    const { generations, ...rest } = JSON.parse(state) as { generations: { manifest_sha256: string }[] };
    put(`${dir}.push`, "state.json", JSON.stringify({ ...rest, generations: generations.map((entry, g) => (g === 0 ? { ...entry, manifest_sha256: "0".repeat(64) } : entry)) }));
    expect(prune()).toBe("the bucket holds another archive of a generation");
    expect(bulk(dir)).toHaveLength(3);
    put(`${dir}.push`, "state.json", state);
    expect(Number(prune())).toBeGreaterThan(0);
    expect(bulk(dir)).toEqual(["generations/g000002/stream.jsonl"]);
    expect(await cli(["push", "--run-dir", dir])).toBe(0); // a pruned run is still a run the push goes on with
    expect(await cli(["release", "--run-dir", dir])).toBe(0);
    const home = join(root, "home");
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", home])).toBe(0);
    expect(bulk(home)).toHaveLength(3);
  }, 60_000);

  it("a slim copy is a run neither the watchdog nor the loop goes on with, and nothing is adopted from it", async () => {
    for (const path of ["run-config.json", "generations/g000001/manifest.json"]) put(dir, path, `${jcs(JSON.parse(readFileSync(join(dir, path), "utf8")) as Json)}\n`); // as the driver writes them
    watchdog("run");
    expect(await cli(["push", "--run-dir", dir])).toBe(0);
    const [home, slim] = [join(root, "home"), join(root, "slim")];
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", home])).toBe(0);
    expect(python(NEWEST, home)).toMatch(/^Committed\(generation=1,/); // the control: a whole pull is a run
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", slim, "--slim"])).toBe(0);
    expect(refusals(slim)).toEqual(["watch_state_invalid"]);
    // The resume and the provenance (which an adoption reads) both begin with the newest generation, whole.
    expect(python(NEWEST, slim)).toBe("g000001: its files differ from its manifest");
    const provenance = (runDir: string) => spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "provenance", "--run-dir", runDir, "--out", join(root, "provenance")], { encoding: "utf8" });
    const refused = provenance(slim);
    expect(refused.status, refused.stderr).not.toBe(0);
    expect(refused.stderr).toContain("its files differ from its manifest");
    expect(await cli(["push", "--run-dir", slim], { openStore: newStore })).toBe(1); // nor is it the source of another archive
    const paths = ["stream.jsonl", "learner-3.safetensors", "episodes/a.json", "members/m0/stream.jsonl", "learner-3.json", "generation.json", "x/stream.jsonl", "records/battle.json"];
    expect(python(PRUNABLE, ...paths)).toBe(JSON.stringify(paths.filter((path) => isBulkFile(`generations/g000001/${path}`))));
  }, 60_000);

  it("the list the campaign command writes at each of its ends is one the archive's reader takes", () => {
    const folder = join(root, "listed.campaign");
    for (const [path, text] of [["campaign.json", "{}"], ["pair-identity.json", "{}"], ["pair-tests.json", "{}"], ["shards/shard-001.jsonl", '{"index":1}\n{"ind'], ["tests/shard-000.jsonl", '{"index":0}\n'], ["logs/play.log", "x"], [".lock", ""], ["shards/shard-002.jsonl.part", "x"]] as const) put(folder, path, text);
    for (const state of ["passed", "difference", "unplayable", "tests_failed", "rule_not_met", "hours_used", "stopped"]) {
      const said = python(FINISH, folder, state, RUN_KEY, CONFIG_HASH, DATASET_HASH);
      const bytes = readFileSync(join(folder, "files.json"));
      const list = readRunCampaignFiles(JSON.parse(bytes.toString("utf8")));
      expect(Buffer.from(runCampaignFilesBytes(list)).equals(bytes), state).toBe(true);
      expect({ ...list, files: list.files.map((file) => file.path) }).toEqual({
        schema_version: 1, data_class: "synthetic", run_key: RUN_KEY, run_config_hash: CONFIG_HASH, generation: 40, dataset_hashes: [DATASET_HASH], state,
        files: ["campaign.json", "pair-identity.json", "pair-tests.json", "shards/shard-001.jsonl", "tests/shard-000.jsonl"],
      });
      for (const { path, size, sha256 } of list.files) expect([size, sha256], path).toEqual([readFileSync(join(folder, path)).byteLength, sha256Of(readFileSync(join(folder, path)))]);
      expect(said.includes("DONE"), state).toBe(state === "passed");
    }
    expect(readFileSync(join(folder, "shards/shard-001.jsonl"), "utf8")).toBe('{"index":1}\n'); // the torn line was cut before it was listed
  }, 60_000);
});
