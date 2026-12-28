// The worker threads that build opponent sheet blocks (`sheet-pool.ts`) and the service each of them runs: the blocks and their order against the same call on this
// thread is `native-sheet-generation.test.ts`; here is what happens when something goes wrong, and that no thread outlives its process or holds it.
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ACTIVE_FORMAT, activeFormatSample, readTrainingRunConfig, resolveFormat, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { sharedSheetPool, sheetBuild, SheetPool, trapScenariosOf } from "../src/sheet-pool.ts";
import { CONTRADICTION_ENV, createSheetService } from "../src/sheet-service.ts";
import { engine } from "./support.ts";
import { blindRule, metRule, trapTask } from "./trap-contradiction-play.ts";

const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest });
const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")) as { model: { encoder: object } });
const configOf = (options: object): TrainingRunConfig => readTrainingRunConfig({ ...tiny, model: { ...tiny.model, encoder: { ...tiny.model.encoder, options } } });
const config = configOf({ opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } });

/** The first requests of a committed battle, as an Episode of its first seat holds them. */
const taskOf = (file: string): SheetTask => {
  const battle = JSON.parse(readFileSync(new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}/random/${file}.json`, import.meta.url), "utf8")) as { teams: { p1: SheetTask["team"] }; channels: { p1: { lines: string[] } } };
  const { lines } = battle.channels.p1;
  const ends = lines.flatMap((line, at) => (line.startsWith("|request|{") && !line.includes('"wait":true') ? [at + 1] : [])).slice(0, 3);
  return { player: "p1", lines: lines.slice(0, ends.at(-1)), ends, team: battle.teams.p1, regime: "closed" };
};
const task = taskOf("b00");
const { ends } = task;
/** A battle whose own team holds nothing that takes part in trapping (the first one's does). */
const calm = taskOf("b01");

/** A stand-in service whose one method runs `body` with the request. */
const standIn = (body: string): string => `data:text/javascript,${encodeURIComponent(`export const createSheetService = () => ({ answer: (request) => { ${body} } });`)}`;
const pools: SheetPool[] = [];
const poolOf = (size: number, module?: string, limits?: ConstructorParameters<typeof SheetPool>[3]): SheetPool => {
  const pool = new SheetPool(size, { config }, module, limits);
  pools.push(pool);
  return pool;
};
afterEach(async () => void (await Promise.all(pools.splice(0).map((pool) => pool.close()))));

describe("the sheet service", () => {
  it("builds an Episode's blocks, the same with a fresh setup for the next generation", () => {
    const service = createSheetService({ config }, engine);
    const [one, again, next] = [1, 1, 2].map((generation, id) => service.answer({ id, generation, task })) as [ReturnType<typeof service.answer>, ReturnType<typeof service.answer>, ReturnType<typeof service.answer>];
    if (!("built" in one && "built" in again && "built" in next)) throw new Error("a block was not built");
    expect(one.built.blocks).toHaveLength(ends.length);
    expect(one.built.counts.requests).toBe(ends.length);
    expect(one.built.ms).toBeGreaterThan(0);
    for (const { built } of [again, next]) expect(built.blocks).toEqual(one.built.blocks);
  });

  it("leaves out the trapping scenarios it need not play, says how many, and builds the same blocks", () => {
    const [all, needed] = [createSheetService({ config }, engine), createSheetService({ config, scenarios: "needed" }, engine)];
    let skipped = 0;
    for (const generation of [1, 2, 3]) {
      const request = { id: generation, generation, task: calm };
      const [plain, one] = [all.answer(request), needed.answer(request)];
      if (!("built" in plain && "built" in one)) throw new Error("a block was not built");
      expect(one.built.blocks).toEqual(plain.built.blocks);
      expect(plain.built).not.toHaveProperty("scenarios");
      // The first Episode plays each candidate once; from then on this thread knows them.
      if (generation === 1) expect(one.built.scenarios?.replayed).toBeGreaterThan(0);
      skipped += one.built.scenarios?.skipped ?? 0;
    }
    expect(skipped).toBeGreaterThan(0);
  });

  it("plays every scenario on an engine that reads otherwise than the committed table, and says so", () => {
    const real = engine.sim.Dex;
    const other = Object.create(engine, { sim: { value: Object.create(engine.sim, { Dex: { value: Object.create(real, { mod: { value: (name: string) => {
      const dex = real.mod(name);
      const abilities = Object.create(dex.abilities, { all: { value: () => [] } }) as object;
      return Object.create(dex, { abilities: { value: abilities } }) as object;
    } } }) } }) } }) as typeof engine;
    expect(createSheetService({ config, scenarios: "needed" }, other).answer({ id: 1, generation: 1, task })).toMatchObject({ built: { scenarios: { skipped: 0, replayed: 0 } } });
  });

  it("plays the left-out scenarios of a replayed block after all, and only of such a block", () => {
    const counts = [1_000_000, 0].map((ppm) => createSheetService({ config, scenarios: "needed" }, engine, metRule(ppm)).answer({ id: 1, generation: 1, task: calm }));
    const [all, none] = counts.map((answer) => ("built" in answer ? answer.built.scenarios : undefined));
    expect(none?.skipped).toBeGreaterThan(0);
    expect(none?.replayed).toBe(0);
    expect(all).toEqual({ skipped: 0, replayed: none?.skipped });
  });

  it.each([["at a candidate's first scenario", false], ["in a replayed block", true]] as const)("a contradiction %s fails the build and leaves the mark, which quotes nothing", (_when, share) => {
    const folder = mkdtempSync(join(tmpdir(), "contradiction-"));
    const mark = join(folder, "contradiction");
    const answer = (hidden: boolean): unknown => createSheetService({ config, scenarios: "needed" }, engine, blindRule(share)).answer({ id: 1, generation: 1, task: trapTask(hidden) });
    try {
      vi.stubEnv(CONTRADICTION_ENV, mark);
      // The request shows the flag, so its scenarios are played: no contradiction. Neither is an Episode that cannot be read.
      expect(answer(false)).toHaveProperty("built");
      expect(createSheetService({ config, scenarios: "needed" }, engine).answer({ id: 1, generation: 1, task: { ...task, lines: ["|"], ends: [1] } })).toHaveProperty("defect");
      expect(existsSync(mark)).toBe(false);
      expect(answer(true)).toEqual({ id: 1, defect: "the opponent sheet blocks of an Episode could not be built (TrapEffectsError)" });
      expect(readFileSync(mark, "utf8")).toBe("trap_contradiction\n");
      vi.stubEnv(CONTRADICTION_ENV, undefined);
      expect(answer(true)).toHaveProperty("defect");
    } finally {
      vi.unstubAllEnvs();
      rmSync(folder, { recursive: true });
    }
  });

  it("reads which scenarios to play from the environment", () => {
    expect([{}, { ARENEON_TRAP_SCENARIOS: "all" }, { ARENEON_TRAP_SCENARIOS: "needed" }].map(trapScenariosOf)).toEqual(["all", "all", "needed"]);
    expect(() => trapScenariosOf({ ARENEON_TRAP_SCENARIOS: "none" })).toThrow("all or needed");
  });

  it("names the class of what went wrong and nothing of the channel", () => {
    const secret = "|tier|a line of the channel";
    expect(createSheetService({ config }, engine).answer({ id: 7, generation: 1, task: { ...task, lines: [secret], ends: [1] } })).toEqual({ id: 7, defect: "the opponent sheet blocks of an Episode could not be built (SheetInputError)" });
    expect(createSheetService({ config: configOf({}) }, engine).answer({ id: 8, generation: 1, task })).toEqual({ id: 8, defect: "the opponent sheet blocks of an Episode could not be built (Error)" });
  });
});

describe("the sheet pool", () => {
  it("gives each caller its own Episode's blocks, whatever order the threads finish in", async () => {
    // The first request is answered last.
    const pool = poolOf(3, standIn(`const until = performance.now() + (request.task.ends[0] === 0 ? 300 : 0); while (performance.now() < until); return { id: request.id, built: { blocks: [], counts: request.task.ends[0], ms: 1 } };`));
    const built = await Promise.all(Array.from({ length: 9 }, (_, n) => pool.build(1, { ...task, ends: [n] })));
    expect(built.map(({ counts }) => counts)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("refuses the one Episode whose blocks cannot be built and goes on", async () => {
    const pool = poolOf(1);
    await expect(pool.build(1, { ...task, lines: ["|"], ends: [1] })).rejects.toThrow("could not be built (SheetInputError)");
    expect((await pool.build(1, task)).blocks).toHaveLength(ends.length);
    expect(pool.failed).toBe(false);
  });

  it("fails everybody who waits, and everybody after, when a thread fails or ends", async () => {
    for (const [body, said] of [["throw new Error('x');", "an opponent sheet worker failed"], ["process.exit(0);", "an opponent sheet worker ended"]] as const) {
      const pool = poolOf(2, standIn(`if (request.task.ends[0] === 0) { ${body} } for (;;);`));
      const waiting = [1, 0].map((n) => pool.build(1, { ...task, ends: [n] }));
      for (const one of await Promise.allSettled(waiting)) expect(String((one as PromiseRejectedResult).reason)).toContain(said);
      await expect(pool.build(1, task)).rejects.toThrow(said);
      expect(pool.failed).toBe(true);
    }
  });

  const LIMITS = { sheet_start_ms: 60_000, sheet_task_ms: 60_000, sheet_heap_mib: 512 };
  const HANGS = "if (request.task.ends[0] === 0) for (;;); return { id: request.id, built: { blocks: [], counts: 5, ms: 1 } };";

  it("ends every thread when one hangs, and says which limit it passed", async () => {
    const pool = poolOf(2, standIn(HANGS), { ...LIMITS, sheet_task_ms: 400 });
    const waiting = [0, 1, 0].map((n) => pool.build(1, { ...task, ends: [n] }));
    const [hung, healthy, queued] = await Promise.allSettled(waiting);
    expect(healthy).toMatchObject({ status: "fulfilled", value: { counts: 5 } });
    for (const one of [hung, queued]) expect(String((one as PromiseRejectedResult).reason)).toBe("SheetPoolError: an opponent sheet worker hangs: it passed the limit sheet_task_ms = 400 of config/native/helper-limits.v1.json");
    await expect(pool.build(1, task)).rejects.toThrow("sheet_task_ms");
    expect(pool.failed).toBe(true);
  });

  it("fails when a thread takes too long to load", async () => {
    await expect(poolOf(1, "data:text/javascript,for (;;);", { ...LIMITS, sheet_start_ms: 400 }).build(1, task)).rejects.toThrow("it passed the limit sheet_start_ms = 400");
  });

  it("holds against a task neither the time it waited for its turn nor the thread's own start", async () => {
    // Eight tasks of 150 ms for one thread that needs 500 ms to load: far longer than 700 ms in all, no single one near it.
    const slow = standIn("const until = performance.now() + 150; while (performance.now() < until); return { id: request.id, built: { blocks: [], counts: 5, ms: 1 } };").replace("data:text/javascript,", `data:text/javascript,${encodeURIComponent("const loaded = performance.now() + 500; while (performance.now() < loaded);")}`);
    const pool = poolOf(1, slow, { ...LIMITS, sheet_task_ms: 700 });
    expect(await Promise.all(Array.from({ length: 8 }, () => pool.build(1, task)))).toHaveLength(8);
    await new Promise((resolve) => setTimeout(resolve, 900)); // and an idle thread has no clock
    expect(pool.failed).toBe(false);
  });

  it("ends a thread whose heap grows without end", async () => {
    const pool = poolOf(1, standIn("const kept = []; for (let i = 0; ; i++) kept.push({ i, text: 'x' + i });"), { ...LIMITS, sheet_heap_mib: 64 });
    await expect(pool.build(1, task)).rejects.toThrow("an opponent sheet worker passed the limit sheet_heap_mib = 64 of config/native/helper-limits.v1.json");
  });

  it("leaves nothing behind that holds its process after a hung thread", () => {
    const script = `
      import { readdirSync } from "node:fs";
      import { SheetPool } from ${JSON.stringify(new URL("../src/sheet-pool.ts", import.meta.url).href)};
      const threads = () => readdirSync("/proc/self/task");
      const others = threads();
      const pool = new SheetPool(2, {}, ${JSON.stringify(standIn(HANGS))}, ${JSON.stringify({ ...LIMITS, sheet_task_ms: 400 })});
      const own = threads().filter((id) => !others.includes(id));
      const said = await pool.build(1, { ends: [0] }).catch((error) => error.name);
      await pool.close();
      // The pool's own threads, not a count: Node starts and ends others when it likes. One that stays keeps this loop, and the limit below ends it.
      while (threads().some((id) => own.includes(id))) await new Promise((next) => setTimeout(next, 5));
      console.log(said, own.length);`;
    expect(spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8", timeout: 60_000 })).toMatchObject({ status: 0, signal: null, stdout: "SheetPoolError 2\n" });
  });

  it("fails when a thread cannot start", async () => {
    await expect(poolOf(1, "data:text/javascript,throw new Error('x')").build(1, task)).rejects.toThrow("an opponent sheet worker failed");
  });

  it("has at least one thread", () => {
    for (const size of [0, 1.5]) expect(() => new SheetPool(size, { config })).toThrow("a whole number of at least 1");
  });

  it("keeps a process's threads for the same key and makes new ones for another, or after a failure", async () => {
    const module = standIn("process.exit(0);");
    const first = await sharedSheetPool("a", () => poolOf(1, module));
    expect(await sharedSheetPool("a", () => poolOf(1, module))).toBe(first);
    await expect(first.build(1, task)).rejects.toThrow();
    const second = await sharedSheetPool("a", () => poolOf(1, module));
    expect(second).not.toBe(first);
    expect(await sharedSheetPool("b", () => poolOf(1, module))).not.toBe(second);
    expect(second.failed).toBe(true);
  });

  it("builds a generation's blocks for its writers, with the threads of the generation before", async () => {
    const [first, second] = [await sheetBuild(config, 2, 1), await sheetBuild(config, 2, 2)];
    const built = await Promise.all([first(task), second(task)]);
    const own = createSheetService({ config }, engine).answer({ id: 0, generation: 1, task });
    for (const { blocks, counts } of built) expect({ id: 0, built: { blocks, counts, ms: expect.any(Number) as number } }).toEqual(own);
    // The test's own end of the process's pool: another key closes it.
    await sharedSheetPool("done", () => poolOf(1, standIn("return request;")));
  });

  it("lets its process end while the threads are idle, and waits for a block that is asked for", () => {
    const script = (last: string): string => `
      import { SheetPool } from ${JSON.stringify(new URL("../src/sheet-pool.ts", import.meta.url).href)};
      const pool = new SheetPool(2, {}, ${JSON.stringify(standIn("const until = performance.now() + 200; while (performance.now() < until); return { id: request.id, built: { blocks: [], counts: 5, ms: 1 } };"))});
      ${last}`;
    const run = (last: string) => spawnSync(process.execPath, ["--input-type=module", "-e", script(last)], { encoding: "utf8", timeout: 60_000 });
    expect(run("")).toMatchObject({ status: 0, signal: null });
    expect(run("console.log((await pool.build(1, {})).counts);")).toMatchObject({ status: 0, signal: null, stdout: "5\n" });
  });
});
