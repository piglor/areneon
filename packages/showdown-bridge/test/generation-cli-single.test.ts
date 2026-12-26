// The single-lineage flow of `runGenerationCli` in process, with the worker client and the play functions stubbed: a game
// process that starts further ones, a further one, and the output lines each prints.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadEngine } from "../src/engine.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { writeCheckpoint } from "./checkpoint-store.ts";
import { activeFormatSample } from "../src/active-sample.ts";
import { engineDataPath } from "../src/engine-data.ts";

/** The options each stubbed worker client was made with (the handshake statement is among them). */
/** How many times a stubbed worker client was started. */
const started = { count: 0 };
const made: { features?: { feature_set: string; feature_set_hash: string }; args?: string[] }[] = [];
vi.mock("../src/policy-worker.ts", async (original) => ({
  ...(await original<typeof import("../src/policy-worker.ts")>()),
  PolicyWorkerClient: class {
    constructor(options: (typeof made)[number]) {
      made.push(options);
    }
    start = (): Promise<void> => (started.count++, Promise.resolve());
    close = (): Promise<void> => Promise.resolve();
    peakRssBytes = (): number => 1234;
  },
}));
/** Makes the named setup function throw something that is no refusal. */
const hooks = { failing: "" };
const unexpected = (name: string): void => {
  if (hooks.failing === name) throw new TypeError(`${name} broke`);
};
vi.mock("../src/league-generation.ts", async (original) => {
  const real = await original<typeof import("../src/league-generation.ts")>();
  return {
  ...real,
  featureSetup: (...args: Parameters<typeof real.featureSetup>) => (unexpected("features"), real.featureSetup(...args)),
  sheetSetup: (...args: Parameters<typeof real.sheetSetup>) => (unexpected("sheet"), real.sheetSetup(...args)),
  labelSetup: (...args: Parameters<typeof real.labelSetup>) => (unexpected("labels"), real.labelSetup(...args)),
  playGeneration: () => Promise.resolve({ training_set_hash: "t".repeat(64), set: { examples: 7 } }),
  playEntries: () => Promise.resolve([{ game: 1, row: {}, episodes: [] }]),
  writeGeneration: () => undefined,
  };
});
vi.mock("../src/parent-link.ts", async (original) => ({ ...(await original<typeof import("../src/parent-link.ts")>()), exitWhenParentDies: () => Promise.resolve("d".repeat(64)) }));
const { runGenerationCli } = await import("../src/generation-cli.ts");
const { featureSetup, trainingTeamPool } = await import("../src/league-generation.ts");

const dir = mkdtempSync(join(tmpdir(), "areneon-cli-single-"));
const PREVIEW = writeCheckpoint(dir, "preview");
const BATTLE = writeCheckpoint(dir, "battle");
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("the single-lineage flow of play-generation, in process", () => {
  const file = join(dir, "tiny.json");
  writeFileSync(file, JSON.stringify(activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")))));
  readTrainingRunConfig(JSON.parse(readFileSync(file, "utf8")));
  const base = (out: string): string[] => ["--config", file, "--generation", "1", "--policy-id", `policy:${"a".repeat(64)}`, "--preview", PREVIEW, "--battle", BATTLE, "--run-dir", dir, "--engine-data", engineDataPath(GOLDEN_FORMAT), "--encoder-version", "enc1:x", "--worker-python", "none", "--out", out];
  const source = (engine: Parameters<typeof trainingTeamPool>[0]) => trainingTeamPool(engine);

  it("plays a generation, writes it and prints the summary and the peak memory", async () => {
    const lines: string[] = [];
    expect(await runGenerationCli(base(join(dir, "o1")), (line) => lines.push(line), source)).toBe(0);
    expect(JSON.parse(lines[0] as string)).toMatchObject({ generation: 1, training_set_hash: "t".repeat(64), examples: 7 });
    expect(JSON.parse(lines[1] as string).resource_usage).toMatchObject({ policy_worker_peak_rss_bytes: 1234 });
  }, 120_000);

  it("starts the policy workers of a native generation only when a game is routed to one (beginGame starts it), and of any other generation up front", async () => {
    const runner = () => Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } });
    started.count = 0;
    expect(await runGenerationCli(nativeArgs(join(dir, "lazy1"), "lazy1"), () => undefined, source, "play.ts", undefined, undefined, undefined, runner)).toBe(0);
    expect(await runGenerationCli([...nativeArgs(join(dir, "lazy2"), "lazy2"), "--native-wave"], () => undefined, source, "play.ts", undefined, undefined, undefined, runner)).toBe(0);
    expect(started.count).toBe(0);
    started.count = 0;
    expect(await runGenerationCli(base(join(dir, "lazy3")), () => undefined, source)).toBe(0);
    expect(started.count).toBe(1);
  }, 120_000);

  it("plays a further game process's slice and leaves its entries and its peak memory", async () => {
    const out = join(dir, "o2");
    expect(await runGenerationCli([...base(out), "--shard", "1/2", "--episodes-dir", join(dir, "e")], () => undefined, source, "play.ts")).toBe(0);
    expect(readFileSync(join(out, "shard.jsonl"), "utf8")).toContain('"game":1');
    expect(JSON.parse(readFileSync(join(out, "usage.json"), "utf8"))).toHaveProperty("policy_worker_peak_rss_bytes", 1234);
  }, 120_000);

  it("starts a further game process with the flags it needs and merges what it leaves", async () => {
    const script = join(dir, "fake-shard.mjs");
    writeFileSync(script, `import { mkdirSync, writeFileSync } from "node:fs"; const out = process.argv[process.argv.indexOf("--out") + 1]; mkdirSync(out, { recursive: true }); writeFileSync(out + "/shard.jsonl", JSON.stringify({ game: 1, row: {}, episodes: [] }) + "\\n"); process.stdin.resume(); setTimeout(() => process.exit(0), 50);`);
    const lines: string[] = [];
    expect(await runGenerationCli([...base(join(dir, "o3")), "--game-processes", "2"], (line) => lines.push(line), source, script)).toBe(0);
    expect(JSON.parse(lines[0] as string)).toMatchObject({ examples: 7 });
  }, 120_000);

  it("times its phases when asked to", async () => {
    const lines: string[] = [];
    expect(await runGenerationCli([...base(join(dir, "o4")), "--profile"], (line) => lines.push(line), source)).toBe(0);
    expect(lines.length).toBeGreaterThan(1);
  }, 120_000);

  it("refuses a further game process whose starter's pool file is not there", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      expect(await runGenerationCli([...base(join(dir, "o5")), "--shard", "1/2", "--pool-file", join(dir, "missing-pool.json")], () => undefined, source, "play.ts")).toBe(1);
      expect(error.mock.calls.flat().join(" ")).toMatch(/shared team pool/);
    } finally {
      error.mockRestore();
    }
  }, 120_000);

  it("rethrows what is no refusal from the feature, sheet and label setups", async () => {
    for (const name of ["features", "sheet", "labels"]) {
      hooks.failing = name;
      await expect(runGenerationCli(base(join(dir, `o-${name}`)), () => undefined, source)).rejects.toThrow(`${name} broke`);
    }
    hooks.failing = "";
  }, 120_000);

  it("plays with the candidate feature set the config names, in a process of its own and in a further one", async () => {
    const raw = JSON.parse(readFileSync(file, "utf8")) as { model: { encoder: { options?: unknown } } };
    const set = (hash: string): void => void (raw.model.encoder.options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    set("0".repeat(64));
    let hash = "";
    try {
      featureSetup(loadEngine(), readTrainingRunConfig(raw));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    set(hash);
    const featured = join(dir, "featured.json");
    writeFileSync(featured, JSON.stringify(raw));
    const args = (out: string): string[] => ["--config", featured, ...base(out).slice(2)];
    const lines: string[] = [];
    expect(await runGenerationCli(args(join(dir, "o6")), (line) => lines.push(line), source)).toBe(0);
    expect(JSON.parse(lines[0] as string)).toMatchObject({ examples: 7 });
    expect(await runGenerationCli([...args(join(dir, "o7")), "--shard", "1/2"], () => undefined, source, "play.ts")).toBe(0);
  }, 120_000);

  const nativeArgs = (out: string, name: string): string[] => {
    const state = join(dir, `${name}-state.json`);
    writeFileSync(state, "{}");
    return [...base(out), "--native-state", state, "--native-summary", join(dir, `${name}-summary.json`), "--routed-policy-id", `policy:${"e".repeat(64)}`];
  };

  it("writes the summary a native generation hands back and prints its result", async () => {
    const lines: string[] = [];
    const runner = () => Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } });
    expect(await runGenerationCli(nativeArgs(join(dir, "n1"), "n1"), (line) => lines.push(line), source, "play.ts", undefined, undefined, undefined, runner)).toBe(0);
    expect(JSON.parse(readFileSync(join(dir, "n1-summary.json"), "utf8"))).toEqual({ committed_attempt: 1, events: [] });
    expect(JSON.parse(lines[0] as string)).toMatchObject({ examples: 3 });
  }, 120_000);

  it("writes the summary of a generation that did not commit before it fails, so its events outlive it", async () => {
    const aborted = { aborted: true, message: "x", committed_attempt: null, attempts: [], events: [{ kind: "mode", seq: 0 }], discard_failed: false };
    const runner = () => Promise.reject(Object.assign(new Error("the generation was not committed"), { summary: aborted }));
    await expect(runGenerationCli(nativeArgs(join(dir, "n2"), "n2"), () => undefined, source, "play.ts", undefined, undefined, undefined, runner)).rejects.toThrow(/not committed/);
    expect(JSON.parse(readFileSync(join(dir, "n2-summary.json"), "utf8"))).toEqual(aborted);
    // An error with no aborted summary leaves no file.
    const plain = () => Promise.reject(new Error("boom"));
    await expect(runGenerationCli(nativeArgs(join(dir, "n3"), "n3"), () => undefined, source, "play.ts", undefined, undefined, undefined, plain)).rejects.toThrow("boom");
    expect(() => readFileSync(join(dir, "n3-summary.json"))).toThrow();
  }, 120_000);

  it("plays a native generation with the candidate feature set: the worker handshake states it and the runner is handed its configs", async () => {
    const raw = JSON.parse(readFileSync(file, "utf8")) as { model: { encoder: { options?: unknown } } };
    const set = (hash: string): void => void (raw.model.encoder.options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    set("0".repeat(64));
    let hash = "";
    try {
      featureSetup(loadEngine(), readTrainingRunConfig(raw));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const withConfig = (config: string, args: string[]): string[] => ["--config", config, ...args.slice(2)];
    set(hash);
    const good = join(dir, "native-featured.json");
    writeFileSync(good, JSON.stringify(raw));
    const seen: { features?: unknown }[] = [];
    const runner = (context: { features?: unknown }) => (seen.push(context), Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } }));
    made.length = 0;
    expect(await runGenerationCli(withConfig(good, nativeArgs(join(dir, "n4"), "n4")), () => undefined, source, "play.ts", undefined, undefined, undefined, runner)).toBe(0);
    expect(made.map((options) => options.features)).toEqual([{ feature_set: "probe-damage/1", feature_set_hash: hash }]);
    expect(seen[0]?.features).toMatchObject({ feature_set: "probe-damage/1" });
    // A config that names another feature set hash than this checkout computes is refused before any worker starts or any game is played.
    set("1".repeat(64));
    const bad = join(dir, "native-featured-bad.json");
    writeFileSync(bad, JSON.stringify(raw));
    made.length = 0;
    seen.length = 0;
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      expect(await runGenerationCli(withConfig(bad, nativeArgs(join(dir, "n5"), "n5")), () => undefined, source, "play.ts", undefined, undefined, undefined, runner)).toBe(1);
      expect(error.mock.calls.flat().join(" ")).toMatch(/candidate feature set/);
    } finally {
      error.mockRestore();
    }
    expect(made).toEqual([]);
    expect(seen).toEqual([]);
  }, 120_000);

  it("hands the native probe router's opt-in to the runner, and refuses a half-given or pointless one before any game is played", async () => {
    const raw = JSON.parse(readFileSync(file, "utf8")) as { model: { encoder: { options?: unknown } } };
    const set = (hash: string): void => void (raw.model.encoder.options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    set("0".repeat(64));
    let hash = "";
    try {
      featureSetup(loadEngine(), readTrainingRunConfig(raw));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    set(hash);
    const featured = join(dir, "router-featured.json");
    writeFileSync(featured, JSON.stringify(raw));
    const withConfig = (args: string[]): string[] => ["--config", featured, ...args.slice(2)];
    const seen: { native_probe?: unknown }[] = [];
    const runner = (context: { native_probe?: unknown }) => (seen.push(context), Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } }));
    const run = (args: string[]) => runGenerationCli(args, () => undefined, source, "play.ts", undefined, undefined, undefined, runner);
    expect(await run(withConfig(nativeArgs(join(dir, "r1"), "r1")))).toBe(0);
    expect(seen[0]?.native_probe).toBeUndefined();
    const hashArg = "a".repeat(64);
    expect(await run([...withConfig(nativeArgs(join(dir, "r2"), "r2")), "--native-probe-ledger", "ledger.jsonl", "--native-probe-admission-hash", hashArg])).toBe(0);
    expect(seen[1]?.native_probe).toEqual({ ledger: "ledger.jsonl", admission_hash: hashArg });
    expect(await run([...withConfig(nativeArgs(join(dir, "r3"), "r3")), "--native-probe-ledger", "ledger.jsonl"])).toBe(0);
    expect(seen[2]?.native_probe).toEqual({ ledger: "ledger.jsonl" });
    const before = seen.length;
    await expect(run([...withConfig(nativeArgs(join(dir, "r4"), "r4")), "--native-probe-admission-hash", hashArg])).rejects.toThrow(/--native-probe-admission-hash needs --native-probe-ledger/);
    await expect(run([...withConfig(nativeArgs(join(dir, "r5"), "r5")), "--native-probe-ledger", "ledger.jsonl", "--native-probe-admission-hash", "xyz"])).rejects.toThrow(/64 hex/);
    await expect(run([...base(join(dir, "r6")), "--native-probe-ledger", "ledger.jsonl"])).rejects.toThrow(/--native-probe-ledger is for a native generation/);
    // Without the candidate feature set the generation asks no probe query: the router would be dead weight.
    await expect(run([...nativeArgs(join(dir, "r7"), "r7"), "--native-probe-ledger", "ledger.jsonl"])).rejects.toThrow(/candidate feature set/);
    expect(seen).toHaveLength(before);
  }, 120_000);

  it("starts the runner's own work before the team pool is read, hands it back in the context and ends it on every path", async () => {
    const steps: string[] = [];
    const pairs: unknown[] = [];
    const done = { training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } };
    const early = { handle: "the host", cancel: () => (steps.push("cancel"), Promise.resolve()) };
    const runnerOf = (outcome: "ok" | "fail") =>
      Object.assign(
        (context: { early?: unknown }) => (steps.push(context.early === early ? "run" : "run without it"), outcome === "ok" ? Promise.resolve(done) : Promise.reject(new Error("the generation failed"))),
        { start: (wave: unknown, pair: unknown) => (steps.push(`start ${JSON.stringify(wave)}`), pairs.push(pair), early) },
      );
    const logged: typeof source = (engine) => (steps.push("pool"), source(engine));
    const run = (args: string[], runner: ReturnType<typeof runnerOf>, pool: typeof source = logged) => runGenerationCli(args, () => undefined, pool, "play.ts", undefined, undefined, undefined, runner);
    expect(await run([...nativeArgs(join(dir, "e1"), "e1"), "--native-wave", "--native-workers", "2"], runnerOf("ok"))).toBe(0);
    expect(steps).toEqual(['start {"workers":2}', "pool", "run", "cancel"]);
    // What it starts serves this generation's pair, from the run's own store.
    const args = nativeArgs(join(dir, "e1"), "e1");
    const flag = (name: string): string => args[args.indexOf(name) + 1] as string;
    expect(pairs).toEqual([{ run_dir: flag("--run-dir"), preview: flag("--preview"), battle: flag("--battle") }]);
    steps.length = 0;
    await expect(run([...nativeArgs(join(dir, "e2"), "e2"), "--native-wave"], runnerOf("fail"))).rejects.toThrow(/the generation failed/);
    expect(steps).toEqual(["start {}", "pool", "run", "cancel"]);
    steps.length = 0;
    const broken: typeof source = () => {
      steps.push("pool");
      throw new Error("the pool is unreadable");
    };
    await expect(run([...nativeArgs(join(dir, "e3"), "e3"), "--native-wave"], runnerOf("ok"), broken)).rejects.toThrow(/the pool is unreadable/);
    expect(steps).toEqual(["start {}", "pool", "cancel"]);
    steps.length = 0;
    expect(await run(nativeArgs(join(dir, "e4"), "e4"), runnerOf("ok"))).toBe(0); // no wave: nothing to start
    expect(steps).toEqual(["pool", "run without it"]);
  }, 120_000);

  it("hands --native-wave and --native-routed to the runner, and refuses them out of place before any game is played", async () => {
    const seen: { native_wave?: unknown; pair?: unknown; batch1?: () => unknown }[] = [];
    const runner = (context: { native_wave?: unknown; pair?: unknown; batch1?: () => unknown }) => (seen.push(context), Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } }));
    const run = (args: string[]) => runGenerationCli(args, () => undefined, source, "play.ts", undefined, undefined, undefined, runner);
    expect(await run(nativeArgs(join(dir, "w0"), "w0"))).toBe(0);
    expect(seen[0]?.native_wave).toBeUndefined();
    expect(await run([...nativeArgs(join(dir, "w1"), "w1"), "--native-wave"])).toBe(0);
    expect(seen[1]?.native_wave).toEqual({});
    const given = nativeArgs(join(dir, "w1"), "w1");
    expect(seen[1]?.pair).toEqual(Object.fromEntries([["run_dir", "--run-dir"], ["preview", "--preview"], ["battle", "--battle"]].map(([key, name]) => [key, given[given.indexOf(name as string) + 1]])));
    // The wave's re-score gets a factory of the batch-1 control worker (a client of the run's own checkpoints; nothing starts until the re-score does).
    const madeBefore = made.length;
    expect(typeof seen[1]?.batch1).toBe("function");
    seen[1]?.batch1?.();
    expect(made).toHaveLength(madeBefore + 1);
    expect(made[madeBefore]?.args).toContain("areneon_ml.worker");
    expect(made[madeBefore]?.args).not.toContain("--inference-max-batch");
    expect(await run([...nativeArgs(join(dir, "w2"), "w2"), "--native-wave", "--native-routed", "0"])).toBe(0);
    expect(seen[2]?.native_wave).toEqual({ routed: 0 });
    expect(await run([...nativeArgs(join(dir, "w3"), "w3"), "--native-wave", "--native-routed", "8"])).toBe(0);
    expect(seen[3]?.native_wave).toEqual({ routed: 8 });
    expect(await run([...nativeArgs(join(dir, "w3b"), "w3b"), "--native-wave", "--native-threads", "5"])).toBe(0);
    expect(seen[4]?.native_wave).toEqual({ threads: 5 });
    expect(await run([...nativeArgs(join(dir, "w3c"), "w3c"), "--native-wave", "--native-routed", "1", "--native-threads", "1"])).toBe(0);
    expect(seen[5]?.native_wave).toEqual({ routed: 1, threads: 1 });
    expect(await run([...nativeArgs(join(dir, "w3f"), "w3f"), "--native-wave", "--native-workers", "3"])).toBe(0);
    expect(seen[6]?.native_wave).toEqual({ workers: 3 });
    expect(await run([...nativeArgs(join(dir, "w3i"), "w3i"), "--native-wave", "--native-unit-threads", "12"])).toBe(0);
    expect(seen[7]?.native_wave).toEqual({ unit_threads: 12 });
    const before = seen.length;
    await expect(run([...nativeArgs(join(dir, "w3g"), "w3g"), "--native-workers", "3"])).rejects.toThrow(/--native-workers is for a --native-wave/);
    for (const bad of ["0", "-1", "x", "1.5", "1000"]) {
      await expect(run([...nativeArgs(join(dir, "w3h"), "w3h"), "--native-wave", `--native-workers=${bad}`])).rejects.toThrow(/--native-workers is a whole number from 1 to 999/);
    }
    await expect(run([...nativeArgs(join(dir, "w3d"), "w3d"), "--native-threads", "5"])).rejects.toThrow(/--native-threads is for a --native-wave/);
    await expect(run([...nativeArgs(join(dir, "w3j"), "w3j"), "--native-unit-threads", "12"])).rejects.toThrow(/--native-unit-threads is for a --native-wave/);
    for (const bad of ["2", "-1", "x", "1.5", "1025"]) {
      await expect(run([...nativeArgs(join(dir, "w3k"), "w3k"), "--native-wave", `--native-unit-threads=${bad}`])).rejects.toThrow(/--native-unit-threads is a whole number from 3 to 1024/);
    }
    for (const bad of ["0", "-1", "x", "1.5", "1025"]) {
      await expect(run([...nativeArgs(join(dir, "w3e"), "w3e"), "--native-wave", `--native-threads=${bad}`])).rejects.toThrow(/--native-threads is a whole number from 1 to 1024/);
    }
    await expect(run([...base(join(dir, "w4")), "--native-wave"])).rejects.toThrow(/--native-wave is for a native generation/);
    await expect(run([...nativeArgs(join(dir, "w5"), "w5"), "--native-routed", "2"])).rejects.toThrow(/--native-routed is for a --native-wave/);
    for (const bad of ["9", "-1", "x", "1.5"]) {
      await expect(run([...nativeArgs(join(dir, "w6"), "w6"), "--native-wave", `--native-routed=${bad}`])).rejects.toThrow(/--native-routed is a whole number from 0 to 8/);
    }
    expect(seen).toHaveLength(before);
  }, 120_000);

  it("passes the batch seam's statistics hook to the native runner and reports it", async () => {
    const lines: string[] = [];
    const write = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      const runner = (context: { seam?: { on_seam_stats?: (stats: import("../src/probe-batch.ts").SeamStats) => void } }) => {
        context.seam?.on_seam_stats?.({ builds: 1, rounds: 1, queries: 2, builds_per_flush: { "2": 1 }, queries_per_round: { "2": 1 }, asks_per_issue: {}, held_forced: 0 });
        return Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1, events: [] } });
      };
      expect(await runGenerationCli([...nativeArgs(join(dir, "n6"), "n6"), "--batch-seam"], (line) => lines.push(line), source, "play.ts", undefined, undefined, undefined, runner)).toBe(0);
      expect(write.mock.calls.flat().join("")).toMatch(/batch seam: .*"queries":2/);
    } finally {
      write.mockRestore();
    }
  }, 120_000);
});
