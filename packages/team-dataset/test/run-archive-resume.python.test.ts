// Losing a rented machine costs at most the generation in flight. A real tiny run on CPU (the Python driver, Node and the
// policy worker) reads its inputs from one in-memory bucket and pushes each committed generation to another; the driver's
// process group is SIGKILLed in generation 2, everything the machine had is deleted, and a new machine fetches the inputs,
// pulls the results into an empty directory and runs the same command. It must end byte for byte where a run that was never
// interrupted ends. Its generations hold records of refused games: every one is still there after each move, and the count over
// the run is the same. It needs the project's Python environment; without it the file is skipped, unless
// ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { execFileSync, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { InMemoryObjectStore } from "@areneon/object-store";
import { ACTIVE_FORMAT, engineDataPath, generationName, importPaste, readRunArchiveIndex, teamHash } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { keepRefusedGame, readRefusedGame, REFUSED_GAMES, type RefusedGameCause } from "../src/refused-games.ts";
import { indexesPrefix, openRun, runArchiveLayout, sha256Of } from "../src/run-archive.ts";
import { isBulkFile, pullRun } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { noteWithoutGames } from "../src/run-archive-without-games.ts";
import { buildRunInputs, fetchRunInputs, runInputLayout, uploadRunInputs } from "../src/run-inputs.ts";
import { put, watchState } from "./run-archive-support.ts";
import { COMMIT, configFor, configText, RUN_KEY, SOURCE } from "./run-inputs-support.ts";
import { engine, FORMAT } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const DATA = engineDataPath(ACTIVE_FORMAT);
/** Names the processes of one run, wherever they went: it is in the environment of every one. */
const MARK = "ARENEON_DRILL_MARK";
/** What the watchdog's state file says of a run's refused games, up to a generation. */
const COUNT = "import json, sys; from pathlib import Path; from areneon_ml.loop.watchdog import Judge; print(json.dumps(Judge(Path(sys.argv[1]), None, done=int(sys.argv[2])).refused_state()))";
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
  /** The run as it was after generation 1. */
  const afterOne = (): string => join(root, "after-one");

  const runDir = (): string => join(machine, "run");
  const args = (generations: number): string[] => [
    "-I", "-m", "areneon_ml.loop", "run", "--config", join(machine, "inputs/run-config.json"), "--run-dir", runDir(), "--engine-data", DATA,
    "--generations", String(generations), "--node", process.execPath, "--worker-python", PYTHON,
  ];
  const run = (generations: number): { learner_state_hash: string; resumed_from: number | null; played: number[] } =>
    JSON.parse(execFileSync(PYTHON, args(generations), { encoding: "utf8", env })) as never;
  const fetchInputs = () => fetchRunInputs({ store: inputs, engine, runKey: RUN_KEY, outDir: join(machine, "inputs"), headCommit: () => COMMIT });
  const provenance = (from: string, out: string): void => void execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "provenance", "--run-dir", from, "--out", out], { env });
  const pull = (store: InMemoryObjectStore, toGoOn = false) => pullRun({ store, toGoOn, runKey: RUN_KEY, out: runDir(), provenance, sheetConfig: () => "" });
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

  /**
   * Records of games of a generation that is still to be played, where a broken-off try leaves them for the next one: the driver commits them with it.
   * This run plays on Showdown, so nothing else would write any.
   */
  const refuse = async (generation: number, games: readonly (readonly [game: number, cause: RefusedGameCause, attempt: number])[]): Promise<void> => {
    const [p1, p2] = readFileSync(join(SOURCE, "teams-dev.jsonl"), "utf8").split("\n", 2).map((line) => importPaste(engine, (JSON.parse(line) as { paste: string }).paste)) as [never, never];
    const dir = join(runDir(), "generations", `.${REFUSED_GAMES}.${generationName(generation)}.partial`);
    mkdirSync(dir, { recursive: true });
    const place = {
      dir, engine, log: () => undefined, known_synthetic: new Set([teamHash(p1), teamHash(p2)]),
      run: { run_key: RUN_KEY, generation, backend_commit: "a".repeat(40), networks: { preview: "b".repeat(64), battle: "c".repeat(64) }, max_turns: 3, module_sha256: () => null },
    };
    for (const [game, cause, attempt] of games) {
      const at = [{ player: "p1" as const, turn: 0, request_seq: 1, native: [], ...(cause === "refused_choice" ? { choice: "default" } : {}) }];
      await keepRefusedGame(place, { attempt, format_id: FORMAT, seed: "sodium,00000000000000000000000000000001", seats: { p1: "a", p2: "b" }, teams: { p1, p2 } }, { game, cause, at, choices: [] });
    }
  };
  /** The records in the committed generations by path, each read whole. */
  const records = (): Record<string, string> => {
    const found = Object.fromEntries(Object.entries(tree()).filter(([path]) => /^generations\/g[0-9]{6}\/refused-games\//.test(path)));
    for (const path of Object.keys(found)) expect(readRefusedGame(readFileSync(join(runDir(), path), "utf8")).generation, path).toBe(Number(path.slice(13, 19)));
    return found;
  };
  const counted = (generation: number): unknown => JSON.parse(execFileSync(PYTHON, ["-I", "-c", COUNT, runDir(), String(generation)], { encoding: "utf8", env }));

  /** The living processes of a killed run: those of its group, and those with its mark in their environment. */
  const alive = (group: number, mark: string): { grouped: number[]; marked: number[] } => {
    const about = (pid: string, name: string): string => {
      try {
        return readFileSync(`/proc/${pid}/${name}`, "latin1");
      } catch {
        return ""; // ended meanwhile
      }
    };
    const pids = readdirSync("/proc").filter((name) => /^[0-9]+$/.test(name));
    const fields = (pid: string): string[] => about(pid, "stat").split(") ").at(-1)?.split(" ") ?? []; // state, parent, group
    return {
      grouped: pids.filter((pid) => fields(pid)[2] === String(group) && fields(pid)[0] !== "Z").map(Number),
      marked: pids.filter((pid) => about(pid, "environ").split("\0").includes(`${MARK}=${mark}`)).map(Number),
    };
  };

  /** Run to generation 2 and SIGKILL the driver's whole process group once `ready` holds; nothing of it may be left. */
  async function killedWhen(ready: () => boolean): Promise<void> {
    const mark = randomUUID();
    const child = spawn(PYTHON, args(2), { env: { ...env, [MARK]: mark }, detached: true, stdio: "ignore" });
    const group = child.pid as number;
    const ended = new Promise<void>((resolve) => child.once("close", () => resolve()));
    for (const deadline = Date.now() + 240_000; !ready(); ) {
      if (child.exitCode !== null || Date.now() > deadline) throw new Error("the driver ended or stalled before the kill point");
      await new Promise((resolve) => setTimeout(resolve, 2));
    }
    // The search finds the driver now, by both ways, so finding nothing afterwards means something.
    const before = alive(group, mark);
    expect(before.grouped).toContain(group);
    expect(before.marked).toContain(group);
    process.kill(-group, "SIGKILL");
    await ended;
    // A survivor could still write to the run. The kernel takes a moment to end all of them.
    await expect.poll(() => alive(group, mark), { timeout: 5000 }).toEqual({ grouped: [], marked: [] });
  }

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "lost-machine-"));
    machine = join(root, "machine");
    const config = join(root, "config.json");
    writeFileSync(config, configText(configFor(join(machine, "inputs/dataset"))));
    inputs = new InMemoryObjectStore(runInputLayout(RUN_KEY));
    await uploadRunInputs(inputs, await buildRunInputs({ engine, configFile: config, datasetDir: SOURCE, commit: COMMIT }));
    await fetchInputs();
    // Game 1 was refused in two attempts: it has two records and counts once.
    await refuse(1, [[1, "candidate_list", 1], [1, "candidate_list", 2], [3, "refused_choice", 2]]);
    run(1);
    expect(Object.keys(records())).toHaveLength(3);
    pushed = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    expect(await push(pushed, { judged_generation: 1, used_seconds: 500 })).toBe(1);
    cpSync(runDir(), afterOne(), { recursive: true });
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

  it("goes on to the same bytes without the bulk files of the older generations", async () => {
    const bucket = await copyOf(pushed);
    await fetchInputs();
    const { left_out } = await pull(bucket, true);
    expect(left_out?.files).toBeGreaterThan(0);
    expect(run(2)).toMatchObject({ resumed_from: 1, played: [2], learner_state_hash: learnerState });
    const left = Object.keys(uninterrupted).filter((path) => path.startsWith("generations/g000000/") && isBulkFile(path));
    expect(left).toHaveLength(left_out?.files as number);
    expect(tree()).toEqual(Object.fromEntries(Object.entries(uninterrupted).filter(([path]) => !left.includes(path))));
    lose();
  }, 300_000);

  it("goes on to the same bytes from a bucket that never had the games", async () => {
    // The first machine after generation 1. What it had is gone afterwards; the kills are above.
    cpSync(afterOne(), runDir(), { recursive: true });
    noteWithoutGames(runDir());
    const bucket = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    expect(await push(bucket, { judged_generation: 1, used_seconds: 500 })).toBe(1);
    const list = async (): Promise<string[]> => {
      const indexes = await Promise.all((await bucket.list(indexesPrefix(RUN_KEY))).map(async (key) => readRunArchiveIndex(JSON.parse(Buffer.from((await bucket.get(key)) as Uint8Array).toString()))));
      return indexes.flatMap((index) => index.left_out?.files.map(({ path }) => path) ?? []);
    };
    const left = await list();
    expect(left).toEqual(Object.keys(uninterrupted).filter((path) => /^generations\/g00000[01]\/(stream\.jsonl$|episodes\/|refused-games\/)/.test(path)));
    expect(left.length).toBeGreaterThan(0);
    lose();

    // Without --to-go-on the loop's own export reads the rebuilt run too, and accepts that exactly these files are missing.
    await fetchInputs();
    await pull(bucket);
    expect(run(2)).toMatchObject({ resumed_from: 1, played: [2], learner_state_hash: learnerState });
    expect(tree()).toEqual(Object.fromEntries(Object.entries(uninterrupted).filter(([path]) => !left.includes(path))));
    expect(await push(bucket, { judged_generation: 2, used_seconds: 800 })).toBe(2);
    expect((await list()).some((path) => path.startsWith("generations/g000002/"))).toBe(true);
    lose();
  }, 300_000);

  it.each([
    ["with every file", false, false],
    ["without the bulk files of the older generations", true, false],
    ["without the games", false, true],
  ])("keeps every record of a refused game, and their count, over two moves %s", async (_, toGoOn, withoutGames) => {
    // The first machine after generation 1, with the records of three refusals.
    cpSync(afterOne(), runDir(), { recursive: true });
    if (withoutGames) noteWithoutGames(runDir());
    const bucket = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    await push(bucket, { judged_generation: 1, used_seconds: 500 });
    const first = records();
    expect(Object.keys(first)).toHaveLength(3);
    expect(counted(1)).toEqual({ refused_choice: 1, wrong_list: 1, wrong_list_since_accepted: 1 });
    lose();

    // The second one plays generation 2, with a record of its own.
    await fetchInputs();
    await pull(bucket, toGoOn);
    expect(records()).toEqual(withoutGames ? {} : first);
    expect(counted(1)).toEqual({ refused_choice: 1, wrong_list: 1, wrong_list_since_accepted: 1 });
    await refuse(2, [[0, "candidate_list", 1]]);
    expect(run(2)).toMatchObject({ resumed_from: 1, played: [2] });
    const both = records();
    expect(Object.keys(both)).toHaveLength(withoutGames ? 1 : 4);
    expect(both).toMatchObject(withoutGames ? {} : first);
    await push(bucket, { judged_generation: 2, used_seconds: 800 });
    lose();

    // The third one has them all.
    await fetchInputs();
    await pull(bucket, toGoOn);
    expect(records()).toEqual(withoutGames ? {} : both);
    expect(counted(2)).toEqual({ refused_choice: 1, wrong_list: 2, wrong_list_since_accepted: 2 });
    lose();
  }, 300_000);
});
