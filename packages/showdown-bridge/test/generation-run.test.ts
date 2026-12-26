// The run scope of `play-generation` (`openGenerationRun`) and one generation's play (`playOneGeneration`): a run opened, played once and
// closed gives what `runGenerationCli` gives; closing is safe to repeat and happens on every path; a closed run plays nothing.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { writeCheckpoint } from "./checkpoint-store.ts";
import { activeFormatSample } from "../src/active-sample.ts";
import { engineDataPath } from "../src/engine-data.ts";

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
const hooks: { fail: boolean; sheet?: { setup: unknown; statement: unknown } } = { fail: false };
vi.mock("../src/league-generation.ts", async (original) => {
  const real = await original<typeof import("../src/league-generation.ts")>();
  return {
    ...real,
    sheetSetup: (...given: Parameters<typeof real.sheetSetup>) => hooks.sheet ?? real.sheetSetup(...given),
    playGeneration: () => (hooks.fail ? Promise.reject(new Error("the generation failed")) : Promise.resolve({ training_set_hash: "t".repeat(64), set: { examples: 7 } })),
    writeGeneration: () => undefined,
  };
});
vi.mock("../src/parent-link.ts", async (original) => ({ ...(await original<typeof import("../src/parent-link.ts")>()), exitWhenParentDies: () => Promise.resolve("d".repeat(64)) }));
const { openGenerationRun, playOneGeneration, requestOf, runGenerationCli, RunClosedError, UsageError } = await import("../src/generation-cli.ts");
const { trainingTeamPool } = await import("../src/league-generation.ts");
type Pool = ReturnType<typeof trainingTeamPool>;

const dir = mkdtempSync(join(tmpdir(), "areneon-run-scope-"));
const PREVIEW = writeCheckpoint(dir, "preview");
const BATTLE = writeCheckpoint(dir, "battle");
const PREVIEW2 = writeCheckpoint(dir, "preview 2");
const BATTLE2 = writeCheckpoint(dir, "battle 2");
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("the run scope and one generation's play", () => {
  const file = join(dir, "tiny.json");
  writeFileSync(file, JSON.stringify(activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")))));
  const base = (out: string): string[] => ["--config", file, "--generation", "1", "--policy-id", `policy:${"a".repeat(64)}`, "--preview", PREVIEW, "--battle", BATTLE, "--run-dir", dir, "--engine-data", engineDataPath(GOLDEN_FORMAT), "--encoder-version", "enc1:x", "--worker-python", "none", "--out", out];
  const counted = () => {
    const calls = { pool: 0 };
    const poolSource = (engine: Parameters<typeof trainingTeamPool>[0]): Pool => (calls.pool++, trainingTeamPool(engine));
    return { calls, poolSource };
  };

  /** Everything one invocation prints: its stdout lines (the memory figure left out) and what it writes to stderr. */
  const observed = async (play: (print: (line: string) => void) => Promise<number>): Promise<{ code: number; lines: string[]; stderr: string }> => {
    const lines: string[] = [];
    let stderr = "";
    const write = vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => ((stderr += String(chunk)), true));
    const error = vi.spyOn(console, "error").mockImplementation((...args: unknown[]) => void (stderr += `${args.join(" ")}\n`));
    try {
      const code = await play((line) => void lines.push(line));
      return { code, lines: lines.filter((line) => !line.startsWith('{"resource_usage"')), stderr };
    } finally {
      write.mockRestore();
      error.mockRestore();
    }
  };
  const nativeRunner = () => async (context: { out: string; generation: number }) => {
    mkdirSync(context.out, { recursive: true });
    writeFileSync(join(context.out, "stream.jsonl"), `generation ${context.generation}\n`);
    process.stderr.write("the runner spoke\n");
    return { training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } };
  };
  const nativeFlags = (out: string, name: string): string[] => {
    const state = join(dir, `${name}-state.json`);
    writeFileSync(state, "{}");
    return [...base(out), "--native-state", state, "--native-summary", join(dir, `${name}-summary.json`), "--routed-policy-id", `policy:${"e".repeat(64)}`];
  };

  it("hands a native generation every policy worker, the first as the client and the rest as peers", async () => {
    const seen: { peers: unknown[] | undefined; client: unknown }[] = [];
    const runner = () => async (context: { out: string; peers?: unknown[] | undefined; client: unknown }) => {
      seen.push({ client: context.client, peers: context.peers });
      mkdirSync(context.out, { recursive: true });
      return { training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } };
    };
    const code = await runGenerationCli([...nativeFlags(join(dir, "p1"), "p1"), "--policy-workers", "3"], () => undefined, counted().poolSource, "play.ts", undefined, undefined, undefined, runner() as never);
    expect(code).toBe(0);
    expect(seen).toHaveLength(1);
    expect(seen[0]?.peers).toHaveLength(2);
    expect(seen[0]?.peers).not.toContain(seen[0]?.client);
  });

  it("hands a native generation the opponent sheet its pair reads, and reports the counts the runner gives back", async () => {
    const setup = { port: "the run's belief" };
    hooks.sheet = { setup, statement: { feature_set: "opponent-sheet/1", feature_set_hash: "f".repeat(64) } };
    made.length = 0;
    try {
      const seen: unknown[] = [];
      const runner = async (context: { out: string; sheet?: unknown; on_sheet_counts?: (game: number, counts: unknown[]) => void }) => {
        seen.push(context.sheet);
        context.on_sheet_counts?.(0, [{ requests: 5, refused: 1, refusals: [{ code: "reader_flagged", count: 1 }] }]);
        mkdirSync(context.out, { recursive: true });
        return { training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } };
      };
      const ran = await observed((print) => runGenerationCli(nativeFlags(join(dir, "ps"), "ps"), print, counted().poolSource, "play.ts", undefined, undefined, undefined, runner as never));
      expect(ran.code).toBe(0);
      expect(seen).toEqual([setup]);
      // the workers of the routed games and the batch-1 re-score state the same source
      expect(made).toEqual([expect.objectContaining({ sheet: hooks.sheet.statement })]);
      expect(ran.stderr).toContain("reader_flagged");
    } finally {
      delete hooks.sheet;
    }
  });

  it("refuses more than six policy workers for a native generation", async () => {
    await expect(runGenerationCli([...nativeFlags(join(dir, "p2"), "p2"), "--policy-workers", "7"], () => undefined, counted().poolSource, "play.ts", undefined, undefined, undefined, nativeRunner() as never)).rejects.toThrow(/at most 6/);
  });

  it("opened, played once and closed, prints and writes what the one-call command does", async () => {
    const whole = await observed((print) => runGenerationCli(base(join(dir, "a")), print, counted().poolSource));
    const split = await observed(async (print) => {
      const run = openGenerationRun(base(join(dir, "b")), { print, poolSource: counted().poolSource });
      try {
        expect(run.closed).toBe(false);
        return await playOneGeneration(run, requestOf(run));
      } finally {
        await run.close();
      }
    });
    expect(split).toEqual(whole);
    expect(JSON.parse(split.lines[0] as string)).toMatchObject({ generation: 1, examples: 7 });
    // The files a generation writes, byte for byte, on the native path (its summary and what the runner leaves in `out`).
    const files = ["stream.jsonl"];
    const nativeWhole = await observed((print) => runGenerationCli(nativeFlags(join(dir, "n1"), "n1"), print, counted().poolSource, "play.ts", undefined, undefined, undefined, nativeRunner()));
    const nativeSplit = await observed(async (print) => {
      const run = openGenerationRun(nativeFlags(join(dir, "n2"), "n2"), { print, poolSource: counted().poolSource, shardScript: "play.ts", nativeRunner: nativeRunner() });
      try {
        return await playOneGeneration(run, requestOf(run));
      } finally {
        await run.close();
      }
    });
    expect(nativeSplit).toEqual(nativeWhole);
    expect(nativeWhole.stderr).toContain("the runner spoke");
    for (const file of files) expect(readFileSync(join(dir, "n2", file))).toEqual(readFileSync(join(dir, "n1", file)));
    expect(readFileSync(join(dir, "n2-summary.json"))).toEqual(readFileSync(join(dir, "n1-summary.json")));
  }, 120_000);

  it("takes the generation's own values from the request", async () => {
    const lines: string[] = [];
    const run = openGenerationRun(base(join(dir, "c")), { print: (line) => lines.push(line), poolSource: counted().poolSource });
    try {
      expect(requestOf(run)).toEqual({ generation: 1, preview: PREVIEW, battle: BATTLE, policy_id: `policy:${"a".repeat(64)}`, out: join(dir, "c") });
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

  it("loads the pool again after a load that failed", async () => {
    let calls = 0;
    const poolSource = (engine: Parameters<typeof trainingTeamPool>[0]): Pool => {
      if (++calls === 1) throw new Error("the pool could not be read");
      return trainingTeamPool(engine);
    };
    const run = openGenerationRun(base(join(dir, "k")), { print: () => undefined, poolSource });
    try {
      expect(() => run.loadPool({})).toThrow(/could not be read/);
      expect((await run.loadPool({})).teams.length).toBeGreaterThan(0);
      expect(calls).toBe(2);
    } finally {
      await run.close();
    }
  });

  it("starts the native runner's work once, also when it started nothing, until it is ended", async () => {
    const run = openGenerationRun(base(join(dir, "l")), { print: () => undefined, poolSource: counted().poolSource });
    const start = vi.fn(() => undefined);
    run.startEarly(start);
    run.startEarly(start);
    expect(start).toHaveBeenCalledTimes(1);
    await run.endEarly();
    run.startEarly(start);
    expect(start).toHaveBeenCalledTimes(2);
    await run.close();
  });

  it("gives a later generation setups of its own", async () => {
    const run = openGenerationRun(base(join(dir, "m")), { print: () => undefined, poolSource: counted().poolSource });
    try {
      expect(run.setupForGeneration()).toEqual({ features: run.single?.features, sheet: run.single?.sheet });
      expect(run.setupForGeneration()).toEqual({ features: undefined, sheet: undefined });
    } finally {
      await run.close();
    }
  });

  it("plays a second generation with game processes: its own checkpoints and a pool file its children are vouched for", async () => {
    const record = join(dir, "children.jsonl");
    const script = join(dir, "recording-shard.mjs");
    writeFileSync(
      script,
      `import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"; import { createHash } from "node:crypto";
const arg = (name) => process.argv[process.argv.indexOf(name) + 1];
let seen = "";
process.stdin.on("data", (chunk) => {
  seen += chunk;
  const line = /^pool ([0-9a-f]{64})\\n/m.exec(seen);
  if (line === null) return;
  const digest = createHash("sha256").update(readFileSync(arg("--pool-file"))).digest("hex");
  appendFileSync(${JSON.stringify(record)}, JSON.stringify({ generation: arg("--generation"), preview: arg("--preview"), battle: arg("--battle"), policy: arg("--policy-id"), vouched: line[1] === digest }) + "\\n");
  mkdirSync(arg("--out"), { recursive: true });
  writeFileSync(arg("--out") + "/shard.jsonl", JSON.stringify({ game: 1, row: {}, episodes: [] }) + "\\n");
  setTimeout(() => process.exit(0), 20);
});`,
    );
    const { calls, poolSource } = counted();
    const run = openGenerationRun([...base(join(dir, "p")), "--game-processes", "2"], { print: () => undefined, poolSource, shardScript: script });
    try {
      expect(await playOneGeneration(run, requestOf(run))).toBe(0);
      const second = { ...requestOf(run), generation: 2, preview: PREVIEW2, battle: BATTLE2, policy_id: `policy:${"f".repeat(64)}` };
      expect(await playOneGeneration(run, second)).toBe(0);
    } finally {
      await run.close();
    }
    expect(calls.pool).toBe(1);
    const children = readFileSync(record, "utf8").trim().split("\n").map((line) => JSON.parse(line) as Record<string, unknown>);
    expect(children).toEqual([
      { generation: "1", preview: PREVIEW, battle: BATTLE, policy: `policy:${"a".repeat(64)}`, vouched: true },
      { generation: "2", preview: PREVIEW2, battle: BATTLE2, policy: `policy:${"f".repeat(64)}`, vouched: true },
    ]);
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
