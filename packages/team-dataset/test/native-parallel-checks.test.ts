// The shadow check and the re-score side by side (`parallel_checks`): they really overlap, every outcome is the one of the two run one after the other, and nothing
// is handed back before both have ended. The pinned Showdown stands in for the native engine.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding, runShadow, type ShadowInput, type ShadowReport } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, GOLDEN_FORMAT, loadEngine, type PolicyClient, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { NativeGenerationAborted, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import type { RescoreInput, RescoreWorker } from "../src/native-rescore.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-parallel-checks-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const choiceOf = (query: Parameters<PolicyClient["ask"]>[1]): string => actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) });
const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask: (_battle, query) => Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: choiceOf(query), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never),
});
/** All the probability on the first candidate. */
const priorOf = (query: { candidates: readonly unknown[] }): number[] => query.candidates.map((_, i) => (i === 0 ? 1_000_000 : 0));
/** What the play answered with; `far`: not what the worker answers. */
const playedPriors = (far: boolean): RescoreInput["played"] => (decisions) => new Map(decisions.map(({ key, query }) => [key, far ? priorOf(query).reverse().map((p, i, all) => (all.length === 1 ? 0 : p)) : priorOf(query)]));

type Happened = string[];
const worker = (happened: Happened, before: () => Promise<void> = () => Promise.resolve()) => (): RescoreWorker => ({
  start: async () => {
    happened.push("rescore starts");
    await before();
  },
  close: () => (happened.push("rescore ends"), Promise.resolve()),
  ask: () => Promise.reject(new Error("no second forward")),
  evaluate: (_battle, query) => Promise.resolve({ identity: query.identity, prior_ppm: priorOf(query), value_ppm: 0, choice: choiceOf(query as never) }) as never,
});

/** Showdown as the native engine; in an attempt `corrupt` names, its games' last recorded step is another. */
const standIn = (corrupt: (attempt: number) => boolean = () => false): NativeBackend => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const backend = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
  let attempt = 0;
  return {
    ...backend,
    play: (entries, tools, ctx) => ((attempt = ctx.attempt), backend.play(entries, tools, ctx)),
    steps: (id) => (corrupt(attempt) ? backend.steps(id).map((step, i, all) => (i === all.length - 1 ? { ...step, state_sha256: "f".repeat(64) } : step)) : backend.steps(id)),
  };
};

interface Change {
  parallel?: boolean;
  corrupt?: (attempt: number) => boolean;
  far?: boolean;
  shadow?: (input: ShadowInput) => Promise<ShadowReport | null>;
  worker?: () => RescoreWorker;
  max_attempts?: number;
}
const play = (name: string, change: Change = {}) => {
  const out = join(dir, name);
  mkdirSync(out, { recursive: true });
  return playNativeGeneration({
    options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
    routed_policy_id: `policy:${"d".repeat(64)}`,
    out,
    standing: newStanding(ledger),
    backend: standIn(change.corrupt),
    forms: { forms: [] } as never,
    classes,
    writers: 2,
    now: () => 1_800_000_000,
    route: (plan) => new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game)),
    entities: () => TEAM,
    rescore: { worker: change.worker ?? worker([]), played: playedPriors(change.far === true) },
    ...(change.shadow === undefined ? {} : { shadow: change.shadow }),
    ...(change.max_attempts === undefined ? {} : { max_attempts: change.max_attempts }),
    ...(change.parallel === undefined ? {} : { parallel_checks: change.parallel }),
  });
};
/** Every file of a directory with the hash of its bytes. */
const files = (name: string): Record<string, string> =>
  Object.fromEntries(
    (readdirSync(join(dir, name), { recursive: true, encoding: "utf8" }) as string[])
      .sort()
      .filter((path) => statSync(join(dir, name, path)).isFile())
      .map((path) => [path, createHash("sha256").update(readFileSync(join(dir, name, path))).digest("hex")]),
  );
/** A summary without its times. */
const untimed = (summary: object): unknown => JSON.parse(JSON.stringify(summary, (key, value: unknown) => (key === "ms" ? 0 : value)));
const failureOf = async (run: Promise<unknown>): Promise<NativeGenerationAborted> => {
  const error = await run.then(() => undefined, (e: unknown) => e);
  expect(error).toBeInstanceOf(NativeGenerationAborted);
  return error as NativeGenerationAborted;
};

describe("the shadow check beside the re-score", () => {
  it("runs both at once: each waits for the other to have started", async () => {
    let shadowStarted = (): void => undefined;
    let rescoreStarted = (): void => undefined;
    const shadowing = new Promise<void>((resolve) => (shadowStarted = resolve));
    const rescoring = new Promise<void>((resolve) => (rescoreStarted = resolve));
    const run = await play("both", {
      parallel: true,
      worker: worker([], () => (rescoreStarted(), shadowing)),
      shadow: async (input) => {
        shadowStarted();
        await rescoring;
        return runShadow(input);
      },
    });
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.shadow).toHaveLength(1);
    expect(run.summary.rescore?.sampled).toBeGreaterThan(0);
  }, 60_000);

  it("is off by default: the shadow starts when the re-score has ended", async () => {
    const happened: Happened = [];
    await play("serial", { worker: worker(happened), shadow: (input) => (happened.push("shadow starts"), runShadow(input)) });
    expect(happened).toEqual(["rescore starts", "rescore ends", "shadow starts"]);
  }, 60_000);

  it("commits the same files, events and summary as one after the other, also when the shadow finds a difference", async () => {
    for (const [name, corrupt] of [["clean", () => false], ["differs", (attempt: number) => attempt === 1]] as const) {
      const serial = await play(`${name}-serial`, { corrupt });
      const parallel = await play(`${name}-parallel`, { corrupt, parallel: true });
      expect(parallel.summary.committed_attempt).toBe(name === "clean" ? 1 : 2);
      expect(untimed(parallel.summary)).toEqual(untimed(serial.summary));
      expect(parallel.standing).toEqual(serial.standing);
      expect(files(`${name}-parallel`)).toEqual(files(`${name}-serial`));
    }
  }, 300_000);

  it("a re-score that fails voids the attempt as it does alone, after the shadow has ended, and what the shadow saw is kept", async () => {
    let ended = false;
    const shadow = async (input: ShadowInput): Promise<ShadowReport | null> => {
      const report = await runShadow(input);
      await new Promise((resolve) => setTimeout(resolve, 200));
      ended = true;
      return report;
    };
    const alone = await failureOf(play("far-serial", { far: true, corrupt: () => true, max_attempts: 1 }));
    const beside = await failureOf(play("far-parallel", { far: true, corrupt: () => true, max_attempts: 1, parallel: true, shadow }));
    expect(ended).toBe(true);
    expect(beside.message).toBe(alone.message);
    expect(beside.message).toMatch(/more than the reviewed bound/);
    expect(beside.summary.events).toEqual(alone.summary.events);
    expect(alone.summary.shadow).toEqual([]);
    expect(beside.summary.shadow[0]?.differences.length).toBeGreaterThan(0);
    expect(existsSync(join(dir, "far-parallel", "attempts"))).toBe(false);
    expect(files("far-parallel")).toEqual({});
  }, 120_000);

  it("a shadow that cannot run voids the attempt with its own words, after the re-score has ended", async () => {
    const happened: Happened = [];
    const shadow = (): Promise<never> => Promise.reject(new Error("the replay failed"));
    const failed = await failureOf(play("shadow-throws", { parallel: true, shadow, worker: worker(happened) }));
    expect(failed.message).toBe("the replay failed");
    expect(happened).toEqual(["rescore starts", "rescore ends"]);
    expect(files("shadow-throws")).toEqual({});
    // Both fail: the re-score's failure is the one that is told, as when it runs first.
    const both = await failureOf(play("both-throw", { parallel: true, shadow, far: true }));
    expect(both.message).toMatch(/more than the reviewed bound/);
  }, 120_000);

  it("writes a phase for the two together, beside their own", async () => {
    const log = join(dir, "phases.jsonl");
    writeFileSync(log, "");
    process.env.ARENEON_PHASE_LOG = log;
    try {
      await play("phases", { parallel: true });
    } finally {
      delete process.env.ARENEON_PHASE_LOG;
    }
    const phases = readFileSync(log, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { phase: string }).phase);
    expect(phases.filter((phase) => ["checks", "rescore", "shadow"].includes(phase)).sort()).toEqual(["checks", "rescore", "shadow"]);
    expect(phases.indexOf("checks")).toBeGreaterThan(Math.max(phases.indexOf("rescore"), phases.indexOf("shadow")));
  }, 60_000);

  it("is refused for a generation played in shares, whose parts replay their own games", async () => {
    await expect(playNativeGeneration({ parallel_checks: true, shares: {}, audit: { mode: "full", digest: () => Promise.resolve("") }, options: { generation: 1, config, pool } } as never)).rejects.toThrow(/shares/);
  });
});
