// A run whose machine is lost again and again, at moments nobody chose. A real tiny run on CPU goes on while its generations
// are pushed beside it, as the push command does. At a random moment its whole process group is SIGKILLed, an upload is cut
// off wherever it was, and everything the machine had is deleted. The next machine has nothing but the two buckets. In the
// end the run, and what the bucket holds of it, must be byte for byte that of a run nobody interrupted.
//
// The moments come from a fixed seed, so a failure names its seed; ARENEON_LOST_SEED tries another one. It needs the
// project's Python environment, like run-archive-resume.python.test.ts, which kills at three chosen moments instead.
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { InMemoryObjectStore, type ObjectStore } from "@areneon/object-store";
import { ACTIVE_FORMAT, engineDataPath, generationName } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { indexesPrefix, openRun, runArchiveLayout, sha256Of } from "../src/run-archive.ts";
import { pullRun } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { buildRunInputs, fetchRunInputs, runInputLayout, uploadRunInputs } from "../src/run-inputs.ts";
import { put, watchState } from "./run-archive-support.ts";
import { COMMIT, configFor, configText, RUN_KEY, SOURCE } from "./run-inputs-support.ts";
import { engine } from "./support.ts";

const PYTHON = join(fileURLToPath(new URL("../../../", import.meta.url)), ".venv/bin/python");
const env = { ...(process.env.SHOWDOWN_DIR ? { SHOWDOWN_DIR: process.env.SHOWDOWN_DIR } : {}) };
const SEED = Number(process.env.ARENEON_LOST_SEED ?? "20261224");
const GENERATIONS = 3;
const LOSSES = 5;
/** Of the whole run's time, so that no machine finishes it before several were lost. */
const LONGEST = 0.4;
const LOST = "the machine is lost";
const pause = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** mulberry32: a number in [0, 1) at every call. */
function randomFrom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("a run that loses its machine often", () => {
  let root: string;
  let machine: string;
  let inputs: InMemoryObjectStore;
  let uninterrupted: Record<string, string>;
  /** How long the uninterrupted run took: the losses are spread over that. */
  let whole: number;

  const runDir = (): string => join(machine, "run");
  const args = [] as string[];
  const fetchInputs = () => fetchRunInputs({ store: inputs, engine, runKey: RUN_KEY, outDir: join(machine, "inputs"), headCommit: () => COMMIT });
  const provenance = (from: string, out: string): void => void execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "provenance", "--run-dir", from, "--out", out], { env });
  const pull = (store: ObjectStore) => pullRun({ store, runKey: RUN_KEY, out: runDir(), provenance, sheetConfig: () => "" });
  const lose = (): void => rmSync(machine, { recursive: true, force: true });
  /** Every file of the run by hash, without the lock and the wall-clock times. */
  const tree = (): Record<string, string> =>
    Object.fromEntries(
      readdirSync(runDir(), { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile() && entry.name !== ".lock" && !entry.parentPath.endsWith("/metrics"))
        .map((entry) => join(entry.parentPath, entry.name))
        .sort()
        .map((path) => [path.slice(runDir().length + 1), sha256Of(readFileSync(path))]),
    );

  /** One machine: go on from the bucket, push beside the run, and be lost after `lifetime` ms. Returns whether it was. */
  async function live(bucket: InMemoryObjectStore, lifetime: number, used: number): Promise<boolean> {
    await fetchInputs();
    if ((await bucket.list(indexesPrefix(RUN_KEY))).length > 0) await pull(bucket);
    let lost = false;
    /** Nothing a lost machine still sends arrives. */
    const alive = async <T>(ask: () => Promise<T>): Promise<T> => {
      await pause(20); // so that a loss can fall into an upload
      if (lost) throw new Error(LOST);
      return ask();
    };
    const store: ObjectStore = {
      putIfAbsent: (key, body) => alive(() => bucket.putIfAbsent(key, body)),
      get: (key) => alive(() => bucket.get(key)),
      head: (key) => alive(() => bucket.head(key)),
      list: (prefix) => alive(() => bucket.list(prefix)),
      overwriteCurrent: (body) => bucket.overwriteCurrent(body),
    };
    const child = spawn(PYTHON, args, { env, detached: true, stdio: "ignore" });
    let code: number | null | undefined;
    const ended = new Promise<void>((resolve) => child.once("close", (found) => void ((code = found), resolve())));
    const loss = setTimeout(() => {
      lost = true;
      if (code === undefined) process.kill(-(child.pid as number), "SIGKILL");
    }, lifetime);
    put(`${runDir()}.watch`, "watch.json", watchState({ used_seconds: used }));
    try {
      let watch: WatchLog | null = null;
      for (let confirmed = -1; confirmed < GENERATIONS; await pause(50)) {
        if (code !== undefined && code !== 0 && !lost) throw new Error(`the loop ended with ${String(code)}`);
        if (lost) throw new Error(LOST);
        if (!existsSync(join(runDir(), "generations", generationName(0)))) continue;
        const run = await openRun(runDir());
        watch ??= await WatchLog.open(store, run);
        await watch.push();
        confirmed = (await pushCommitted(store, run, { watch: watch.newest?.sequence ?? null })) ?? -1;
      }
      return false;
    } catch (error) {
      if (!lost) throw error; // what fails on a machine that is being lost is part of the loss
      return true;
    } finally {
      clearTimeout(loss);
      await ended;
    }
  }

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "lost-often-"));
    machine = join(root, "machine");
    args.push("-I", "-m", "areneon_ml.loop", "run", "--config", join(machine, "inputs/run-config.json"), "--run-dir", runDir());
    args.push("--engine-data", engineDataPath(ACTIVE_FORMAT), "--generations", String(GENERATIONS), "--node", process.execPath, "--worker-python", PYTHON, "--keep-records");
    const config = join(root, "config.json");
    writeFileSync(config, configText(configFor(join(machine, "inputs/dataset"))));
    inputs = new InMemoryObjectStore(runInputLayout(RUN_KEY));
    await uploadRunInputs(inputs, await buildRunInputs({ engine, configFile: config, datasetDir: SOURCE, commit: COMMIT }));
    await fetchInputs();
    const start = Date.now();
    execFileSync(PYTHON, args, { env, stdio: "ignore" });
    whole = Date.now() - start;
    uninterrupted = tree();
    lose();
  }, 300_000);
  afterAll(() => rmSync(root, { recursive: true, force: true }));

  it("ends where a run ends that never lost one", async () => {
    const random = randomFrom(SEED);
    const bucket = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    const lives: { lifetime: number; stored: number }[] = [];
    for (let used = 60; ; used += 60) {
      const lifetime = lives.length < LOSSES ? Math.round(random() * whole * LONGEST) : 280_000;
      const lost = await live(bucket, lifetime, used);
      lives.push({ lifetime, stored: (await bucket.list(indexesPrefix(RUN_KEY))).length });
      if (!lost) break;
      lose();
    }
    const said = JSON.stringify({ seed: SEED, whole, lives });
    process.stderr.write(`lost-often: ${said}\n`);
    expect(lives.length, said).toBeGreaterThan(2);
    expect(tree(), said).toEqual(uninterrupted);
    lose();
    // And the copy outside is that run too.
    await pull(bucket);
    expect(tree(), said).toEqual(uninterrupted);
    lose();
  }, 600_000);

  it("goes on when the push first ran after the run had ended, and the machine is lost while it catches up", async () => {
    await fetchInputs();
    execFileSync(PYTHON, args, { env, stdio: "ignore" });
    const bucket = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    put(`${runDir()}.watch`, "watch.json", watchState());
    const run = await openRun(runDir());
    const watch = await WatchLog.open(bucket, run);
    await watch.push();
    const store: ObjectStore = {
      putIfAbsent: async (key, body) => {
        if ((await bucket.list(indexesPrefix(RUN_KEY))).length === 2) throw new Error(LOST);
        await bucket.putIfAbsent(key, body);
      },
      get: (key) => bucket.get(key),
      head: (key) => bucket.head(key),
      list: (prefix) => bucket.list(prefix),
      overwriteCurrent: (body) => bucket.overwriteCurrent(body),
    };
    await expect(pushCommitted(store, run, { watch: watch.newest?.sequence ?? null })).rejects.toThrow(LOST);
    lose();
    await fetchInputs();
    await pull(bucket);
    execFileSync(PYTHON, args, { env, stdio: "ignore" });
    expect(tree()).toEqual(uninterrupted);
  }, 300_000);
});
