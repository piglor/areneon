// The run scope of `play-generation` (`openGenerationRun`) and one generation's play (`playOneGeneration`): a run opened, played once and
// closed gives what `runGenerationCli` gives; closing is safe to repeat and happens on every path; a closed run plays nothing.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { GOLDEN_DIR } from "../src/golden.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const made: unknown[] = [];
vi.mock("../src/policy-worker.ts", async (original) => ({
  ...(await original<typeof import("../src/policy-worker.ts")>()),
  PolicyWorkerClient: class {
    constructor(options: unknown) {
      made.push(options);
    }
    start = (): Promise<void> => Promise.resolve();
    close = (): Promise<void> => Promise.resolve();
    peakRssBytes = (): number => 1234;
  },
}));
const hooks = { fail: false };
vi.mock("../src/league-generation.ts", async (original) => {
  const real = await original<typeof import("../src/league-generation.ts")>();
  return {
    ...real,
    playGeneration: () => (hooks.fail ? Promise.reject(new Error("the generation failed")) : Promise.resolve({ training_set_hash: "t".repeat(64), set: { examples: 7 } })),
    writeGeneration: () => undefined,
  };
});
vi.mock("../src/parent-link.ts", async (original) => ({ ...(await original<typeof import("../src/parent-link.ts")>()), exitWhenParentDies: () => Promise.resolve("d".repeat(64)) }));
const { openGenerationRun, playOneGeneration, requestOf, runGenerationCli, RunClosedError, UsageError } = await import("../src/generation-cli.ts");
const { trainingTeamPool } = await import("../src/league-generation.ts");
type Pool = ReturnType<typeof trainingTeamPool>;

const dir = mkdtempSync(join(tmpdir(), "areneon-run-scope-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("the run scope and one generation's play", () => {
  const file = join(dir, "tiny.json");
  writeFileSync(file, readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"));
  const base = (out: string): string[] => ["--config", file, "--generation", "1", "--policy-id", `policy:${"a".repeat(64)}`, "--preview", "p".repeat(64), "--battle", "b".repeat(64), "--run-dir", dir, "--engine-data", join(GOLDEN_DIR, "engine-data.json"), "--encoder-version", "enc1:x", "--worker-python", "none", "--out", out];
  const counted = () => {
    const calls = { pool: 0 };
    const poolSource = (engine: Parameters<typeof trainingTeamPool>[0]): Pool => (calls.pool++, trainingTeamPool(engine));
    return { calls, poolSource };
  };

  it("opened, played once and closed, prints what the one-call command prints", async () => {
    const whole: string[] = [];
    expect(await runGenerationCli(base(join(dir, "a")), (line) => whole.push(line), counted().poolSource)).toBe(0);
    const split: string[] = [];
    const { poolSource } = counted();
    const run = openGenerationRun(base(join(dir, "b")), { print: (line) => split.push(line), poolSource });
    try {
      expect(run.closed).toBe(false);
      expect(await playOneGeneration(run, requestOf(run))).toBe(0);
    } finally {
      await run.close();
    }
    expect(run.closed).toBe(true);
    expect(split[0]).toBe(whole[0]);
    expect(split).toHaveLength(whole.length); // the memory figure on the last line varies with the process
    expect(JSON.parse(split[0] as string)).toMatchObject({ generation: 1, examples: 7 });
  }, 120_000);

  it("takes the generation's own values from the request", async () => {
    const lines: string[] = [];
    const run = openGenerationRun(base(join(dir, "c")), { print: (line) => lines.push(line), poolSource: counted().poolSource });
    try {
      expect(requestOf(run)).toEqual({ generation: 1, preview: "p".repeat(64), battle: "b".repeat(64), policy_id: `policy:${"a".repeat(64)}`, out: join(dir, "c") });
      expect(await playOneGeneration(run, { ...requestOf(run), generation: 2 })).toBe(0);
      expect(JSON.parse(lines[0] as string)).toMatchObject({ generation: 2 });
    } finally {
      await run.close();
    }
  }, 120_000);

  it("loads the pool once for the run", async () => {
    const { calls, poolSource } = counted();
    const run = openGenerationRun(base(join(dir, "d")), { print: () => undefined, poolSource });
    try {
      expect(await playOneGeneration(run, requestOf(run))).toBe(0);
      expect(await playOneGeneration(run, requestOf(run))).toBe(0);
      expect(calls.pool).toBe(1);
    } finally {
      await run.close();
    }
  }, 120_000);

  it("closes more than once without ending what it holds twice, and ends what the native runner started", async () => {
    const run = openGenerationRun(base(join(dir, "e")), { print: () => undefined, poolSource: counted().poolSource });
    const cancel = vi.fn(() => Promise.resolve());
    expect(run.startEarly(() => ({ handle: "host", cancel }))?.handle).toBe("host");
    expect(run.startEarly(() => ({ handle: "other", cancel }))?.handle).toBe("host");
    await run.close();
    await run.close();
    expect(cancel).toHaveBeenCalledTimes(1);
    await run.endEarly();
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it("closes the run when its generation fails or is refused", async () => {
    const cancel = vi.fn(() => Promise.resolve());
    const runner = Object.assign(() => Promise.reject(new Error("the native generation failed")), { start: () => ({ handle: "host", cancel }) });
    const state = join(dir, "state.json");
    writeFileSync(state, "{}");
    const native = [...base(join(dir, "f")), "--native-state", state, "--native-summary", join(dir, "summary.json"), "--routed-policy-id", `policy:${"e".repeat(64)}`, "--native-wave"];
    await expect(runGenerationCli(native, () => undefined, counted().poolSource, "play.ts", undefined, undefined, undefined, runner)).rejects.toThrow(/the native generation failed/);
    expect(cancel).toHaveBeenCalled();
    hooks.fail = true;
    const run = openGenerationRun(base(join(dir, "g")), { print: () => undefined, poolSource: counted().poolSource });
    try {
      await expect(playOneGeneration(run, requestOf(run))).rejects.toThrow(/the generation failed/);
    } finally {
      hooks.fail = false;
      await run.close();
    }
    expect(run.closed).toBe(true);
    const failing = openGenerationRun(base(join(dir, "h")), { print: () => undefined, poolSource: () => { throw new Error("no pool"); } });
    try {
      await expect(playOneGeneration(failing, requestOf(failing))).rejects.toThrow(/no pool/);
    } finally {
      await failing.close();
    }
    expect(failing.closed).toBe(true);
  }, 120_000);

  it("plays nothing once closed", async () => {
    const run = openGenerationRun(base(join(dir, "i")), { print: () => undefined, poolSource: counted().poolSource });
    const request = requestOf(run);
    await run.close();
    await expect(playOneGeneration(run, request)).rejects.toBeInstanceOf(RunClosedError);
    expect(() => run.loadPool({})).toThrow(RunClosedError);
    expect(() => run.startEarly(() => undefined)).toThrow(RunClosedError);
    expect(made.length).toBeGreaterThan(0);
  }, 120_000);

  it("refuses a run that is not a single lineage", async () => {
    const run = openGenerationRun([...base(join(dir, "j")).filter((_, i, all) => !["--preview", "--battle", "--policy-id"].includes(all[i - 1] as string) && !["--preview", "--battle", "--policy-id"].includes(all[i] as string)), "--calibrate"].map((arg) => (arg === "1" ? "0" : arg)), { print: () => undefined, poolSource: counted().poolSource });
    try {
      expect(run.single).toBeUndefined();
      await expect(playOneGeneration(run, { generation: 0, preview: "", battle: "", policy_id: "", out: "" })).rejects.toBeInstanceOf(UsageError);
    } finally {
      await run.close();
    }
  });
});
