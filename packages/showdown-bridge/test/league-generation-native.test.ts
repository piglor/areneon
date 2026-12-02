// The native play seam of a generation (ADR-032 section 7, N7 S7e): games the route names are played by the native backend port and
// written as Episodes by the native writer; every other game of the generation is played as it always was. With the seam absent,
// or routing nothing, every entry is the one today's path writes.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { actorRule } from "../src/actor-rule.ts";
import { GOLDEN_FORMAT, firstLegal } from "../src/golden.ts";
import { type Engine, loadEngine, type NativeGameRecord, type PolicyClient } from "../src/index.ts";
import { type GamePlan, type GenerationOptions, planGeneration, playEntries, poolShape, trainingTeamPool, type TrainingPool } from "../src/league-generation.ts";
import { runBattle } from "../src/runner.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";

const engine: Engine = loadEngine();
const sample = (name: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8"));
const config = readTrainingRunConfig(sample("tiny"));
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
let pool: TrainingPool;
let dir: string;

function client(): PolicyClient & { beginGame: () => Promise<void> } {
  return {
    beginGame: () => Promise.resolve(),
    ask(_battle, query) {
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
    },
  };
}

beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-play-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** A stand-in native backend: the pinned engine played with first-legal seats, spilled as NativeGameRecords (no omniscient log). */
async function* nativePlay(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
  for (const entry of entries) {
    const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: config.generation.max_turns });
    yield {
      plan_index: entry.game,
      seed: record.seed,
      attempt: 1,
      ledger_hash: "0".repeat(64),
      team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
      channels: structuredClone(record.channels),
      team_hashes: { ...record.team_hashes },
      request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
      choices: structuredClone(record.choices),
      decisions: [],
      winner: record.winner,
      turns: record.turns,
    };
  }
}

const opts = (name: string, change: Partial<GenerationOptions> = {}): GenerationOptions => {
  const out = join(dir, name);
  mkdirSync(join(out, "episodes"), { recursive: true });
  return { engine, config, generation: 1, policy_id: POLICY, client: client(), pool, episodes_dir: join(out, "episodes"), ...change };
};
const stored = (entries: Awaited<ReturnType<typeof playEntries>>): string[] => entries.flatMap((e) => e.stored ?? []).map((s) => s.hash).sort();

describe("the native play seam", () => {
  it("with the seam routing nothing, plays every game as today's path does, under the routed id", async () => {
    const plain = await playEntries(opts("plain"));
    const none = await playEntries(opts("none", { routed_policy_id: ROUTED, native: { route: () => new Set(), play: nativePlay, writers: 2 } }));
    const routedOnly = await playEntries(opts("routed", { policy_id: ROUTED }));
    expect(none.map((e) => e.row.engine)).toEqual(none.map(() => "showdown"));
    expect(none.map(({ row: { engine: _e, ...row }, ...rest }) => ({ ...rest, row }))).toEqual(routedOnly);
    expect(routedOnly.every((e) => !("engine" in e.row))).toBe(true);
    expect(plain.length).toBe(none.length);
  }, 300_000);

  it("plays the routed games natively under the routed id, the rest on Showdown, in plan order, all in one episodes directory", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const native = new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game));
    const played = await playEntries(opts("mixed", { routed_policy_id: ROUTED, native: { route: (entries) => new Set(entries.filter((e) => native.has(e.game)).map((e) => e.game)), play: nativePlay, writers: 2 } }));
    expect(played.map((e) => e.game)).toEqual(plan.map((e) => e.game));
    for (const entry of played) {
      const ids = (entry.stored ?? []).map((s) => s.behaviour_policy_id).filter((id) => id.startsWith("policy:"));
      const own = native.has(entry.game) ? POLICY : ROUTED;
      expect(ids.length).toBeGreaterThan(0);
      expect(ids.every((id) => id === own)).toBe(true);
      expect(entry.row.outcome).toBe("played");
      expect(entry.row.engine).toBe(native.has(entry.game) ? "native" : "showdown");
    }
    const files = readdirSync(join(dir, "mixed", "episodes")).filter((n) => n.endsWith(".json")).map((n) => n.replace(".json", "")).sort();
    expect(files).toEqual(stored(played));
    expect(readdirSync(join(dir, "mixed", "episodes")).some((n) => n.startsWith("."))).toBe(false);
  }, 300_000);

  it("refuses a seam without the spilled path, a route outside this process's games, and a routed id the generation lacks", async () => {
    const native = { route: () => new Set<number>(), play: nativePlay, writers: 1 };
    const { episodes_dir: _drop, ...spill } = opts("a");
    await expect(playEntries({ ...spill, routed_policy_id: ROUTED, native })).rejects.toThrow(/episodes_dir/);
    await expect(playEntries({ ...opts("a2", { routed_policy_id: ROUTED, native }), episodes_dir: join(dir, "a2", "elsewhere") })).rejects.toThrow(/episodes_dir/);
    await expect(playEntries(opts("b", { routed_policy_id: ROUTED, native: { ...native, route: () => new Set([9999]) } }))).rejects.toThrow(/route names a game/);
    await expect(playEntries(opts("c", { native }))).rejects.toThrow(/routed_policy_id/);
  });

  it("fails the generation, and leaves no Episode of the native games behind, when the backend fails partway", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    async function* dying(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      let n = 0;
      for await (const record of nativePlay(entries)) {
        if (n++ === 1) throw new Error("backend down");
        yield record;
      }
    }
    const change = { routed_policy_id: ROUTED, native: { route: () => all, play: dying, writers: 1 } };
    await expect(playEntries(opts("dead", change))).rejects.toThrow("backend down");
    expect(existsSync(join(dir, "dead", "episodes"))).toBe(false);
  }, 300_000);

  it("refuses features, sheets, labels and sheet_regimes with the seam", async () => {
    const native = { route: () => new Set<number>(), play: nativePlay, writers: 1 };
    const base = { routed_policy_id: ROUTED, native };
    await expect(playEntries(opts("f", { ...base, features: {} as never }))).rejects.toThrow(/features, sheets or labels/);
    await expect(playEntries(opts("s", { ...base, sheet: {} as never }))).rejects.toThrow(/features, sheets or labels/);
    await expect(playEntries(opts("l", { ...base, labels: {} as never }))).rejects.toThrow(/features, sheets or labels/);
    // A valid sheet_regimes config, so checkRegimes passes and the seam's own refusal is the one reached.
    const regimes = readTrainingRunConfig({ ...(sample("tiny") as object), sheet_regimes: { open_format: "gen9championsvgc2026regmcbo3", closed_share_ppm: 500_000, open_only_generations: 1, closed_sheet_source: "revealed-only/1" } });
    await expect(playEntries(opts("r", { ...base, config: regimes }))).rejects.toThrow(/sheet_regimes/);
  });

  it("refuses an unknown or repeated game from the backend", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    const make = (bad: (r: NativeGameRecord) => NativeGameRecord[]) =>
      async function* (entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
        for await (const record of nativePlay(entries.slice(0, 1))) for (const r of bad(record)) yield r;
      };
    for (const [name, bad] of [["unknown", (r: NativeGameRecord) => [{ ...r, plan_index: 99999 }]], ["twice", (r: NativeGameRecord) => [r, r]]] as const) {
      const change = { routed_policy_id: ROUTED, native: { route: () => all, play: make(bad), writers: 1 } };
      await expect(playEntries(opts(`bad-${name}`, change))).rejects.toThrow(/did not ask it to play, or returned it twice/);
      expect(existsSync(join(dir, `bad-${name}`, "episodes"))).toBe(false);
    }
  }, 300_000);

  it("fails and leaves no native Episode when the backend returns fewer games than routed without throwing", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    async function* short(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      yield* nativePlay(entries.slice(0, 2));
    }
    const change = { routed_policy_id: ROUTED, native: { route: () => all, play: short, writers: 1 } };
    await expect(playEntries(opts("short", change))).rejects.toThrow(/played 2 of the/);
    expect(existsSync(join(dir, "short", "episodes"))).toBe(false);
  }, 300_000);
});
