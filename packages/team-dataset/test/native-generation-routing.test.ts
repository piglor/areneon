// The `routing` block of a native generation's summary (#1684), through the DEFAULT router (no `route` or `entities` seam): the stand-in native
// engine is the pinned Showdown, the forms table is the real one. The block is a diagnostic: it must not move a byte of what the generation writes.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { gameEntities, newStanding, routePlan, type Standing } from "@areneon/native-engine-bridge";
import { actorRule, GOLDEN_FORMAT, loadEngine, planGeneration, type PolicyClient, poolShape, readFormTable, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

/** The core's types, named through the composition root's own seams (the packaging rule keeps this file off the core package). */
type BackendAdmission = ReturnType<typeof ledgerOf>;
type BattleBackend = ReturnType<NonNullable<Parameters<typeof nativeHost>[0]["natural"]>>;

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const forms = readFormTable(JSON.parse(readFileSync(root(`fixtures/showdown/${GOLDEN_FORMAT}/form-table.json`), "utf8")), { showdown_commit: engine.commit, format_id: GOLDEN_FORMAT });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
let plan: ReturnType<typeof planGeneration>;
/** Entity routing (format 2) on the provisional ledger, as an experiment arm. */
const fresh = (): Standing => newStanding(ledger, "native", { routing_format: 2, tier: "provisional", experiment_arm: true });

type Entry = (typeof plan)[number];
const sideId = (entry: Entry, seat: "p1" | "p2"): string => (entry.opponent !== "self" && entry.policy_seat !== seat ? entry.opponent.policy_id : POLICY);
const entitiesOfGame = (entry: Entry): string[] => gameEntities(pool.teams[entry.teams.p1] as never, pool.teams[entry.teams.p2] as never, forms);
const plain = (entries: readonly Entry[], standing: Standing) =>
  routePlan({ games: entries.map((e) => ({ game: e.game, teams: e.teams, actors: { p1: sideId(e, "p1"), p2: sideId(e, "p2") } })), standing, teams: pool.teams, forms, pool_hash: "x".repeat(64) });

beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  plan = planGeneration(config, 1, poolShape(pool));
  dir = mkdtempSync(join(tmpdir(), "areneon-native-routing-"));
  // Every entity any game of the plan can reach is admitted, so the Showdown games at the start are the scripted-actor ones.
  ledger = ledgerOf([{ count: 60, entities: [...new Set(plan.flatMap(entitiesOfGame))].sort() }]);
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

/** The pinned Showdown standing in for the native engine; the draws of the first step are dropped on the attempts `corrupt` names (a shadow difference). */
const standIn = (corrupt: (attempt: number) => boolean): NativeBackend => {
  let attempt = 0;
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const natural: BattleBackend = { ...real, start: (batch) => real.start(batch).map((r) => (r.ok && corrupt(attempt) ? { ...r, result: { ...r.result, output: { ...r.result.output, draws: [] } } } : r)) as never };
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => natural, forcedBackend: () => real });
  return {
    ...host,
    play(entries, tools, ctx) {
      attempt = ctx.attempt;
      return host.play(entries, tools, ctx);
    },
  };
};
const input = (out: string, backend: NativeBackend, change: Record<string, unknown> = {}) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  out,
  standing: fresh(),
  backend,
  forms,
  classes,
  writers: 2,
  now: () => 1_800_000_000,
  ...change,
});

/** Every file under a directory, by relative path, with its bytes. */
function tree(base: string, at = ""): [string, string][] {
  return readdirSync(join(base, at)).sort().flatMap((name): [string, string][] => {
    const rel = join(at, name);
    return statSync(join(base, rel)).isDirectory() ? tree(base, rel) : [[rel, readFileSync(join(base, rel), "utf8")]];
  });
}

describe("the routing block of a native generation's summary", () => {
  it("is filled by the default router, adds up to the run record, and moves no byte of what the generation writes", async () => {
    const a = join(dir, "default");
    const b = join(dir, "seam");
    mkdirSync(a, { recursive: true });
    mkdirSync(b, { recursive: true });
    const first = await playNativeGeneration(input(a, standIn(() => false)));
    const natives = new Set(plain(plan, fresh()).routes.filter((r) => r.route === "native").map((r) => r.game));
    const second = await playNativeGeneration(input(b, standIn(() => false), { route: () => natives, entities: entitiesOfGame }));
    const routing = first.summary.routing;
    expect(routing).not.toBeNull();
    expect(routing?.native).toBe(first.summary.native.native_games);
    expect(routing?.showdown).toBe(first.summary.native.routed_games);
    expect(routing?.games).toBe(plan.length);
    expect(routing?.details.reduce((n, row) => n + row.count, 0)).toBe(first.summary.native.routed_games);
    expect(first.summary.native.native_games).toBe(natives.size);
    // Episodes, the run record, the stream, the plan: the same bytes with and without the block; the seam path has no block.
    expect(tree(a)).toEqual(tree(b));
    expect(second.summary.routing).toBeNull();
    const { routing: _dropped, ...rest } = first.summary;
    const { routing: _none, ...other } = second.summary;
    expect(rest).toEqual(other);
  }, 600_000);

  it("is null through the route seam", async () => {
    const out = join(dir, "seam-only");
    mkdirSync(out, { recursive: true });
    const run = await playNativeGeneration(input(out, standIn(() => false), { route: () => new Set<number>(), entities: entitiesOfGame }));
    expect(run.summary.routing).toBeNull();
  }, 600_000);

  it("describes the committed attempt: after a revoked attempt the rerun's routing is the one reported", async () => {
    const out = join(dir, "rerun");
    mkdirSync(out, { recursive: true });
    const initial = plain(plan, fresh()).counts;
    const run = await playNativeGeneration(input(out, standIn((attempt) => attempt === 1)));
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.standing.ledger.revoked.length).toBeGreaterThan(0);
    const routing = run.summary.routing;
    expect(routing?.native).toBe(run.summary.native.native_games);
    expect(routing?.showdown).toBe(run.summary.native.routed_games);
    // Attempt 1's counts are the initial ones; the committed attempt routes from the revised standing, so strictly more games are on Showdown.
    expect(routing?.showdown).toBeGreaterThan(initial.showdown);
    expect(routing).toEqual(plain(plan, run.standing).counts);
  }, 600_000);
});
