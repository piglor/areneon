// Losing a rented machine costs at most the generation in flight. A real tiny run on CPU (the Python driver, Node and the
// policy worker) reads its inputs from one in-memory bucket and pushes each committed generation to another; the driver's
// process group is SIGKILLed in generation 2, everything the machine had is deleted, and a new machine fetches the inputs,
// pulls the results into an empty directory and runs the same command. It must end byte for byte where a run that was never
// interrupted ends. It needs the project's Python environment; without it the file is skipped, unless
// ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { InMemoryObjectStore } from "@areneon/object-store";
import { ACTIVE_FORMAT, generationName } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { indexesPrefix, openRun, runArchiveLayout, sha256Of } from "../src/run-archive.ts";
import { pullRun } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { buildRunInputs, fetchRunInputs, runInputLayout, uploadRunInputs } from "../src/run-inputs.ts";
import { put, watchState } from "./run-archive-support.ts";
import { COMMIT, configFor, configText, RUN_KEY, SOURCE } from "./run-inputs-support.ts";
import { engine } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const DATA = join(ROOT, "fixtures/showdown", ACTIVE_FORMAT, "engine-data.json");
const env = { ...(process.env.SHOWDOWN_DIR ? { SHOWDOWN_DIR: process.env.SHOWDOWN_DIR } : {}) };

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("a run that loses its machine", () => {
  let root: string;
  /** All the machine has: its inputs and its run. The path is in the run config, so every machine uses the same one. */
  let machine: string;
  let inputs: InMemoryObjectStore;
  /** The results bucket as it was when generation 1 had been pushed. */
  let pushed: InMemoryObjectStore;
  let uninterrupted: Record<string, string>;
  let learnerState: string;

  const runDir = (): string => join(machine, "run");
  const args = (generations: number): string[] => [
    "-I", "-m", "areneon_ml.loop", "run", "--config", join(machine, "inputs/run-config.json"), "--run-dir", runDir(), "--engine-data", DATA,
    "--generations", String(generations), "--node", process.execPath, "--worker-python", PYTHON,
  ];
  const run = (generations: number): { learner_state_hash: string; resumed_from: number | null; played: number[] } =>
    JSON.parse(execFileSync(PYTHON, args(generations), { encoding: "utf8", env })) as never;
  const fetchInputs = () => fetchRunInputs({ store: inputs, engine, runKey: RUN_KEY, outDir: join(machine, "inputs"), headCommit: () => COMMIT });
  const provenance = (from: string, out: string): void => void execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "provenance", "--run-dir", from, "--out", out], { env });
  const pull = (store: InMemoryObjectStore) => pullRun({ store, runKey: RUN_KEY, out: runDir(), provenance, sheetConfig: () => "" });
  /** What the push command does, with a state as the watchdog leaves it (its own test has the real one). */
  const push = async (store: InMemoryObjectStore, state: object): Promise<number | null> => {
    put(`${runDir()}.watch`, "watch.json", watchState(state));
    const run = await openRun(runDir());
    const watch = await WatchLog.open(store, run);
    await watch.push();
    return pushCommitted(store, run, { watch: watch.newest?.sequence ?? null });
  };
  const lose = (): void => rmSync(machine, { recursive: true, force: true });
  const copyOf = async (store: InMemoryObjectStore): Promise<InMemoryObjectStore> => {
    const copy = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    for (const key of store.keys()) copy.seed(key, (await store.get(key)) as Uint8Array);
    return copy;
  };
  /** Every file of the run by hash; the metrics are wall-clock times and differ on every run. */
  const tree = (): Record<string, string> =>
    Object.fromEntries(
      readdirSync(runDir(), { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile() && entry.name !== ".lock" && !entry.parentPath.endsWith("/metrics"))
        .map((entry) => join(entry.parentPath, entry.name))
        .sort()
        .map((path) => [path.slice(runDir().length + 1), sha256Of(readFileSync(path))]),
    );

  /** Run to generation 2 and SIGKILL the driver's whole process group once `ready` holds. */
  async function killedWhen(ready: () => boolean): Promise<void> {
    const child = spawn(PYTHON, args(2), { env, detached: true, stdio: "ignore" });
    const ended = new Promise<void>((resolve) => child.once("close", () => resolve()));
    for (const deadline = Date.now() + 240_000; !ready(); ) {
      if (child.exitCode !== null || Date.now() > deadline) throw new Error("the driver ended or stalled before the kill point");
      await new Promise((resolve) => setTimeout(resolve, 2));
    }
    process.kill(-(child.pid as number), "SIGKILL");
    await ended;
  }

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "lost-machine-"));
    machine = join(root, "machine");
    const config = join(root, "config.json");
    writeFileSync(config, configText(configFor(join(machine, "inputs/dataset"))));
    inputs = new InMemoryObjectStore(runInputLayout(RUN_KEY));
    await uploadRunInputs(inputs, await buildRunInputs({ engine, configFile: config, datasetDir: SOURCE, commit: COMMIT }));
    await fetchInputs();
    run(1);
    pushed = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    expect(await push(pushed, { judged_generation: 1, used_seconds: 500 })).toBe(1);
    learnerState = run(2).learner_state_hash;
    uninterrupted = tree();
    lose();
  }, 300_000);
  afterAll(() => rmSync(root, { recursive: true, force: true }));

  const partial = (...path: string[]): string => join(runDir(), "generations", `.${generationName(2)}.partial`, ...path);
  const committed = (): boolean => existsSync(join(runDir(), "generations", generationName(2)));
  it.each([
    ["while generation 2 is played", () => existsSync(partial()), false],
    ["while generation 2 is written", () => existsSync(partial("generation.json")), false],
    ["when generation 2 is committed but not in the bucket", committed, true],
  ])("goes on from the bucket after a kill %s", async (_, ready, commits) => {
    const bucket = await copyOf(pushed);
    await fetchInputs();
    await pull(bucket);
    await killedWhen(ready);
    expect(committed()).toBe(commits);
    lose();

    await fetchInputs();
    const receipt = await pull(bucket);
    expect(receipt.index_hashes).toHaveLength(2);
    expect(JSON.parse(readFileSync(`${runDir()}.watch/watch.json`, "utf8"))).toMatchObject({ judged_generation: 1, used_seconds: 500 });
    expect(run(2)).toMatchObject({ resumed_from: 1, played: [2], learner_state_hash: learnerState });
    expect(tree()).toEqual(uninterrupted);
    expect(await push(bucket, { judged_generation: 2, used_seconds: 800 })).toBe(2);
    expect(await bucket.list(indexesPrefix(RUN_KEY))).toHaveLength(3);
    lose();
  }, 300_000);
});
