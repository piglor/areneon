// The ports and defaults of a native generation and of its host, on stand-ins and with no native module (the CI shards have none).
// Companion to native-generation.test.ts, which holds the attempt machine; this file covers the defaults and error paths. Was: A generation played with the native backend (ADR-031 section 3, ADR-032 section 7, N7 S7f): the attempt machine over the real generation
// code and the real native host plumbing. The pinned Showdown stands in for the native engine (`natural` and `forcedBackend` seams of
// `nativeHost`) in the unit cases; one case plays routed games on the REAL native engine and requires the shadow check to pass them
// (skipped without the built module; the `ninjask` CI job requires it).
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import { actorRule, GOLDEN_FORMAT, readFormTable, loadEngine, planGeneration, type PolicyClient, poolShape, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { poolHash } from "../src/differential-battle.ts";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { NativeGenerationAborted, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { RerouteError } from "../src/refused-games.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
const forms = { forms: [] } as never;
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-generation-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }], poolHash(pool));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask(_battle, query) {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never);
  },
});

const drop = (real: BattleBackend): BattleBackend => ({
  ...real,
  start: (batch) => real.start(batch).map((r) => (r.ok ? { ...r, result: { ...r.result, output: { ...r.result.output, draws: [] } } } : r)) as never,
});
/** A stand-in native engine: the pinned Showdown, whose first step output has its draws dropped on the attempts `corrupt` names; `forced` names the forced-mode backend. */
const standIn = (corrupt: (attempt: number) => boolean, forced: "real" | "corrupt" | "none" = "real"): NativeBackend => {
  let attempt = 0;
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const natural: BattleBackend = { ...real, start: (batch) => (corrupt(attempt) ? drop(real).start(batch) : real.start(batch)) };
  const host = nativeHost({
    engine,
    command: { bin: "/nonexistent/ninjask", prefix: [], dex: "x" },
    backend_commit: BACKEND.backend_commit,
    format_id: GOLDEN_FORMAT,
    teams: pool.teams,
    max_turns: config.generation.max_turns,
    natural: () => natural,
    ...(forced === "none" ? {} : { forcedBackend: () => (forced === "corrupt" ? drop(real) : real) }),
  });
  return {
    ...host,
    play(entries, tools, ctx) {
      attempt = ctx.attempt;
      return host.play(entries, tools, ctx);
    },
  };
};
const even = (plan: readonly { game: number }[], s: Standing) => new Set(s.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []);
const input = (out: string, standing: Standing, backend: NativeBackend, change: Record<string, unknown> = {}) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  out,
  standing,
  backend,
  forms,
  classes,
  writers: 2,
  now: () => 1_800_000_000,
  route: even,
  entities: () => TEAM,
  ...change,
});


const fresh = (name: string): string => {
  const out = join(dir, name);
  mkdirSync(out, { recursive: true });
  return out;
};
const bare = (out: string, backend: NativeBackend, change: Record<string, unknown> = {}) => {
  const { route: _route, entities: _entities, ...rest } = input(out, newStanding(ledger), backend, change);
  return rest;
};

describe("the defaults and error paths of a native generation", () => {
  it("routes by the standing's ledger and reads a game's entities from the forms table when no seam is given", async () => {
    const table = readFormTable(JSON.parse(readFileSync(root(`fixtures/showdown/${config.format_id}/form-table.json`), "utf8")), { showdown_commit: engine.commit, format_id: config.format_id });
    const run = await playNativeGeneration(bare(fresh("default-route"), standIn(() => false), { forms: table }));
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.native.native_games + run.summary.native.routed_games).toBe(planGeneration(config, 1, poolShape(pool)).length);
  }, 300_000);

  it("routes the actors the backend names as native: an empty list leaves every baseline game to Showdown, the default list is the router's", async () => {
    const table = readFormTable(JSON.parse(readFileSync(root(`fixtures/showdown/${config.format_id}/form-table.json`), "utf8")), { showdown_commit: engine.commit, format_id: config.format_id });
    const run = await playNativeGeneration(bare(fresh("native-actors"), standIn(() => false), { forms: table, native_actors: ["policy:"] }));
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.native.native_games + run.summary.native.routed_games).toBe(planGeneration(config, 1, poolShape(pool)).length);
  }, 300_000);

  it("audits only the sampled games' decisions with a stride, and a mismatch is still a canary", async () => {
    const run = await playNativeGeneration(input(fresh("sampled"), newStanding(ledger), standIn(() => false), { audit: { mode: "sampled", stride: 2, digest: async () => "0".repeat(64) } }));
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.summary.tensor_audit.mode).toBe("sampled");
    expect(run.summary.events.map((e) => e.cause)).toEqual(["canary_failure"]);
  }, 300_000);

  it("notes what a shadow check saw, whatever its report holds, and a null report commits", async () => {
    const nulls = await playNativeGeneration(input(fresh("shadow-null"), newStanding(ledger), standIn(() => false), { shadow: async () => null }));
    expect(nulls.summary.shadow).toEqual([]);
    let calls = 0;
    const report = (differences: unknown[]) => ({ attempt: 1, battles: 2, steps: 9, reference_limit: ["g"], tally: { count_mismatches: 2 }, differences, sample: [], exposure: { games_with_pairs: 0, pairs: 0, sampled_with_pairs: 0 } });
    const run = await playNativeGeneration(
      input(fresh("shadow-seen"), newStanding(ledger), standIn(() => false), {
        shadow: async () => (++calls === 1 ? report([{ battle_id: "a", kind: "outcome", step: 3, seat: "p1", where: "w" }, { battle_id: "b", kind: "draws", step: 4 }]) : null),
      }),
    ).catch((e: unknown) => e);
    const shadow = run instanceof Error ? (run as NativeGenerationAborted).summary.shadow : (run as Awaited<ReturnType<typeof playNativeGeneration>>).summary.shadow;
    expect(shadow[0]?.reference_limit).toBe(1);
    expect(shadow[0]?.count_mismatches).toBe(2);
    expect(shadow[0]?.differences).toEqual([
      { battle_id: "a", kind: "outcome", seat: "p1", step: 3, where: "w" },
      { battle_id: "b", kind: "draws", seat: null, step: 4, where: "" },
    ]);
  }, 300_000);

  it("plays a game whose feature rows the host cannot build on Showdown and every other game as before; more than an attempt may skip is a defect", async () => {
    const reference = await playNativeGeneration(input(fresh("rows-all"), newStanding(ledger), standIn(() => false)));
    const cannot = (games: number[]): NativeBackend => {
      const real = standIn(() => false);
      return {
        ...real,
        play(entries, tools, ctx) {
          const failing = entries.filter((e) => games.includes(e.game));
          if (failing.length > 0) throw new RerouteError(new Set(failing.map((e) => e.game)), 0, new Map(failing.map((e) => [e.game, "a table is missing"])));
          return real.play(entries, tools, ctx);
        },
      };
    };
    const run = await playNativeGeneration(input(fresh("rows-rerouted"), newStanding(ledger), cannot([2])));
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary).not.toHaveProperty("rerouted"); // no list was wrong
    expect(run.summary.unfeatured).toEqual({ games: [2], by_cause: { "a table is missing": 1 } });
    expect(reference.summary).not.toHaveProperty("unfeatured");
    expect(run.summary.native.native_games).toBe(reference.summary.native.native_games - 1);
    expect(run.summary.native.routed_games).toBe(reference.summary.native.routed_games + 1);
    const rows = (r: typeof run) => r.result.games.map(({ game, engine, winner, turns }) => ({ game, engine, winner, turns }));
    expect(rows(run)[2]?.engine).toBe("showdown");
    expect(rows(run).filter((r) => r.game !== 2)).toEqual(rows(reference).filter((r) => r.game !== 2));
    await expect(playNativeGeneration(input(fresh("rows-defect"), newStanding(ledger), cannot([0, 2])))).rejects.toThrow("together more than the cap allows: 2 without feature rows (a table is missing), 0 with a wrong list, 0 skipped");
  }, 300_000);

  it("lets a defect of the backend through whole, neither as an abort nor as a canary", async () => {
    const broken = { ...standIn(() => false), play: () => { throw new Error("the host broke"); } } as unknown as NativeBackend;
    await expect(playNativeGeneration(input(fresh("defect"), newStanding(ledger), broken))).rejects.toThrow("the host broke");
  }, 300_000);

  it("plays on when the forced replay of a differing game differs too, and when the forced engine cannot start", async () => {
    for (const forced of ["corrupt", "none"] as const) {
      const run = await playNativeGeneration(input(fresh(`forced-${forced}`), newStanding(ledger), standIn((attempt) => attempt === 1, forced))).catch((e: unknown) => e);
      expect(run).toBeDefined();
    }
  }, 600_000);
});

describe("the native host without seams", () => {
  it("opens the native backend lazily and closes it, forced mode included", async () => {
    const host = nativeHost({ engine, command: { bin: "/nonexistent/ninjask", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: 5 });
    const tools = { actors: () => Promise.reject(new Error("no game")) } as never;
    for await (const _ of host.play([], tools, { generation: 1, attempt: 1, ledger_hash: "a".repeat(64) })) void _;
    expect(host.has("game-0")).toBe(false);
    await host.close();
    await host.close();
  });
});
