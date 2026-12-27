// A generation played with the native backend (ADR-031 section 3, ADR-032 section 7, N7 S7f): the attempt machine over the real generation
// code and the real native host plumbing. The pinned Showdown stands in for the native engine (`natural` and `forcedBackend` seams of
// `nativeHost`) in the unit cases; one case plays routed games on the REAL native engine and requires the shadow check to pass them
// (skipped without the built module; the `ninjask` CI job requires it).
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend, BattleStepOutput } from "@areneon/differential/battle";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import { actorRule, batchRunnerOf, featureSetup, GOLDEN_FORMAT, type GamePlan, loadEngine, planGeneration, type PolicyClient, poolShape, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { COMMIT, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { NativeGenerationAborted, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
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
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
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

/** A stand-in native engine: the pinned Showdown, whose first step output has its draws dropped on the attempts `corrupt` names. */
const standIn = (corrupt: (attempt: number) => boolean): NativeBackend => {
  let attempt = 0;
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const natural: BattleBackend = {
    ...real,
    start: (batch) =>
      real.start(batch).map((r) => (r.ok && corrupt(attempt) ? { ...r, result: { ...r.result, output: { ...r.result.output, draws: [] } } } : r)) as never,
  };
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => natural, forcedBackend: () => real });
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

/** The tiny config with the candidate feature set, its feature configs and a worker that states the set. */
function featured() {
  const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
  let hash = "";
  try {
    featureSetup(engine, withSet("0".repeat(64)));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  const config = withSet(hash);
  const features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  return { config, features, worker: Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } }) };
}

/** A probe batch whose answers the pinned probe would not give: every damage answer has one more HP (a planted difference in a native answer). */
const planted = (e: Parameters<typeof batchRunnerOf>[0], configs: Parameters<typeof batchRunnerOf>[1]) => {
  const real = batchRunnerOf(e, configs);
  const bump = (r: ReturnType<typeof real.batch>[number]) => (r.ok && r.result.kind === "computed" && r.result.answer.kind === "damage" ? { ok: true as const, result: { ...r.result, answer: { ...r.result.answer, hp_current: r.result.answer.hp_current + 1 } } } : r);
  return { configs: real.configs, batch: (queries: Parameters<typeof real.batch>[0]) => real.batch(queries).map(bump) };
};
const filesOf = (out: string): string[] => readdirSync(out).sort();

describe("a generation played with the native backend", () => {
  it("commits attempt 1: files, run record counts, and what the driver is handed back", async () => {
    const out = join(dir, "clean");
    mkdirSync(out, { recursive: true });
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false)));
    expect(run.summary.committed_attempt).toBe(1);
    expect(filesOf(out)).toEqual(["episodes", "generation.json", "league-run.json", "plan.json", "stream.jsonl", "training-set.json"]);
    const record = JSON.parse(readFileSync(join(out, "league-run.json"), "utf8")) as { games: number; native: Record<string, number> };
    const plan = planGeneration(config, 1, poolShape(pool));
    expect(record.native).toMatchObject({ native_games: Math.ceil(plan.length / 2), routed_games: Math.floor(plan.length / 2), divergences: 0 });
    expect((record.native.native_games ?? 0) + (record.native.routed_games ?? 0)).toBe(record.games);
    expect(run.summary.events).toEqual([]);
    expect(run.summary.history).toEqual({ generation: 1, entities: [...TEAM].sort() });
    expect(run.summary.tensor_audit).toEqual({ mode: "off", checked: 0, mismatched: 0, ms: 0 });
    expect(run.summary.sheet_blocks).toBeNull();
    // The record a run keeps in `native/`, for the readers written in Python. After a wanted change of its shape: this file alone with `vitest run -u`.
    await expect(`${JSON.stringify(run.summary, null, 1)}\n`).toMatchFileSnapshot(root("fixtures/native-loop/native-summary.json"));
  }, 300_000);

  it("writes the same files whatever order the games end in, forfeits and skips among them", async () => {
    const outs = [join(dir, "in-order"), join(dir, "reversed")] as const;
    for (const [index, out] of outs.entries()) {
      mkdirSync(out, { recursive: true });
      const backend = standIn(() => false);
      const ending: NativeBackend = {
        ...backend,
        async *play(entries, tools, ctx) {
          const games = [];
          for await (const game of backend.play(entries, tools, ctx)) games.push(game);
          const [lost, left] = games as unknown as [{ plan_index: number }, { plan_index: number }];
          const ends = [{ plan_index: lost.plan_index, loser: "p1", winner: "p2", cause: "crash", request_seq: 1, turns: 1, detail: "a rule" }, { plan_index: left.plan_index, skipped: "reader_capacity" }, ...games.slice(2)] as typeof games;
          yield* index === 0 ? ends : ends.reverse();
        },
      };
      await playNativeGeneration(input(out, newStanding(ledger), ending));
    }
    const [first, second] = outs;
    const all = (out: string): string[] => (readdirSync(out, { recursive: true }) as string[]).filter((name) => name.includes(".")).sort();
    expect(all(first).length).toBeGreaterThan(5);
    expect(all(second)).toEqual(all(first));
    for (const name of all(first)) expect(readFileSync(join(second, name), "utf8"), name).toBe(readFileSync(join(first, name), "utf8"));
  }, 300_000);

  it("times its phases when a phase log is named, and writes the same files", async () => {
    const [plain, timed] = [join(dir, "untimed"), join(dir, "timed")];
    const log = join(dir, "phases.jsonl");
    for (const out of [plain, timed]) mkdirSync(out, { recursive: true });
    await playNativeGeneration(input(plain, newStanding(ledger), standIn(() => false)));
    vi.stubEnv("ARENEON_PHASE_LOG", log);
    try {
      await playNativeGeneration(input(timed, newStanding(ledger), standIn(() => false)));
    } finally {
      vi.unstubAllEnvs();
    }
    expect(readFileSync(log, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { phase: string }).phase)).toEqual(["plan", "route", "writing", "stream", "drop_spool", "shadow", "settle", "files", "native_generation_unnamed", "native_generation"]);
    for (const name of ["generation.json", "stream.jsonl", "training-set.json"]) expect(readFileSync(join(timed, name), "utf8")).toBe(readFileSync(join(plain, name), "utf8"));
  }, 300_000);

  it("plays the native seats with the candidate feature set: the rows are in the stream, and the scratch sidecar does not stay", async () => {
    const out = join(dir, "featured");
    mkdirSync(out, { recursive: true });
    const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
    let hash = "";
    try {
      featureSetup(engine, withSet("0".repeat(64)));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const featuredConfig = withSet(hash);
    const features = (featureSetup(engine, featuredConfig) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const worker = Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    const stats: number[] = [];
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { options: { engine, config: featuredConfig, generation: 1, policy_id: POLICY, client: worker, pool, features, on_seam_stats: (s: { builds: number }) => void stats.push(s.builds) } }));
    expect(run.summary.committed_attempt).toBe(1);
    expect(filesOf(out)).toEqual(["episodes", "generation.json", "league-run.json", "plan.json", "stream.jsonl", "training-set.json"]);
    const examples = readFileSync(join(out, "stream.jsonl"), "utf8").trim().split("\n").map((line) => JSON.parse(line) as { candidate_features?: { feature_set_hash: string } });
    expect(examples.length).toBeGreaterThan(0);
    expect(examples.every((example) => example.candidate_features?.feature_set_hash === hash)).toBe(true);
    expect(run.summary.native.native_games).toBeGreaterThan(0);
    expect(stats.length).toBeGreaterThanOrEqual(run.summary.native.native_games);
  }, 600_000);

  it("shadows the native seats' play-time rows against the pinned probe's and counts what it compared (M-B PD)", async () => {
    const out = join(dir, "rows-shadow");
    mkdirSync(out, { recursive: true });
    const { config: featuredConfig, features, worker } = featured();
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { options: { engine, config: featuredConfig, generation: 1, policy_id: POLICY, client: worker, pool, features } }));
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.probe_rows).toHaveLength(1);
    const [seen] = run.summary.probe_rows;
    expect(seen).toMatchObject({ attempt: 1, games: run.summary.native.native_games, without_sidecar: 0, differences: [] });
    expect(seen?.episodes).toBeGreaterThan(0);
    expect(seen?.rows).toBeGreaterThan(0);
    expect(run.summary.native).toMatchObject({ divergences: 0 });
  }, 600_000);

  it("voids a native attempt whose play-time rows differ from the pinned probe's: a canary_failure mode event, Showdown reruns, the evidence names Episode, request and row (M-B PD)", async () => {
    const out = join(dir, "rows-planted");
    mkdirSync(out, { recursive: true });
    const { config: featuredConfig, features, worker } = featured();
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { options: { engine, config: featuredConfig, generation: 1, policy_id: POLICY, client: worker, pool, features, probe_batch: planted } }));
    expect(run.summary.events.map((e) => [e.kind, e.cause])).toEqual([["mode", "canary_failure"]]);
    expect(run.summary.attempts.map((a) => [a.attempt, a.canary_failed])).toEqual([[1, true], [2, false]]);
    expect(run.standing.mode).toBe("showdown");
    expect(run.summary.native.native_games).toBe(0);
    expect(run.summary.probe_rows[0]?.differences.length).toBeGreaterThan(0);
    const first = run.summary.probe_rows[0]?.differences[0] as { episode_hash: string; request_seq: number | null; index: number };
    expect(first.episode_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(Number.isInteger(first.index)).toBe(true);
    expect(existsSync(join(out, "attempts"))).toBe(false);
  }, 600_000);

  it("taints the earlier native generation too when a later one's rows differ", async () => {
    const { config: featuredConfig, features, worker } = featured();
    const play = (name: string, generation: number, standing: Standing, change: Record<string, unknown>) => {
      const out = join(dir, name);
      mkdirSync(out, { recursive: true });
      return playNativeGeneration(input(out, standing, standIn(() => false), { options: { engine, config: featuredConfig, generation, policy_id: POLICY, client: worker, pool, features, ...change } }));
    };
    const first = await play("rows-first", 1, newStanding(ledger), {});
    expect(first.standing.tainted).toEqual([]);
    const second = await play("rows-second", 2, first.standing, { probe_batch: planted });
    expect(second.summary.events.map((e) => [e.kind, e.cause, e.generations ?? e.backend_mode])).toEqual([["taint", "shadow_difference", [1]], ["mode", "canary_failure", "showdown"]]);
    expect(second.standing.tainted).toEqual([1]);
    expect(second.summary.native.native_games).toBe(0);
  }, 600_000);

  it("discards a differing attempt whole and commits attempt 2, with the ledger event handed back", async () => {
    const out = join(dir, "rerun");
    mkdirSync(out, { recursive: true });
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn((attempt) => attempt === 1)));
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.summary.attempts.map((a) => [a.attempt, a.decision.kind])).toEqual([[1, "rerun"], [2, "commit"]]);
    expect(run.summary.events.map((e) => [e.kind, e.attempt])).toEqual([["ledger", 1]]);
    expect(existsSync(join(out, "attempts"))).toBe(false);
    expect(readdirSync(join(out, "episodes")).filter((n) => n.endsWith(".json")).length).toBeGreaterThan(0);
    expect(run.standing.ledger.revoked.length).toBeGreaterThan(0);
  }, 300_000);

  it("treats a failed tensor audit as a canary failure: native play halts and the generation is played on Showdown", async () => {
    const out = join(dir, "canary");
    mkdirSync(out, { recursive: true });
    // The stand-in records no tensor digests, so every audited decision mismatches.
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { audit: { mode: "full", digest: async () => "0".repeat(64) } }));
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.summary.events.map((e) => [e.kind, e.cause])).toEqual([["mode", "canary_failure"]]);
    expect(run.standing.mode).toBe("showdown");
    // The summary keeps what differed: the voided attempt's files are gone, so nothing else says it.
    expect(run.summary.audit_failures).toEqual([{ attempt: 1, comparison: "tensor_digest", plan_index: expect.any(Number), player: expect.stringMatching(/^p[12]$/), request_seqs: expect.arrayContaining([expect.any(Number)]) }]);
    const record = JSON.parse(readFileSync(join(out, "league-run.json"), "utf8")) as { native: Record<string, number> };
    expect(record.native.native_games).toBe(0);
    expect(existsSync(join(out, "attempts"))).toBe(false);
  }, 300_000);

  it("records a native game whose seat forfeits as a scored loss with its cause and no Episodes, and commits", async () => {
    const out = join(dir, "forfeit");
    mkdirSync(out, { recursive: true });
    let asked = 0;
    const failing = client();
    const ask = failing.ask.bind(failing);
    // The routed Showdown games play beside the native ones now, so the failing query is the third of a native (even) game, whatever the interleaving.
    failing.ask = (battle, query) => (Number(battle.split("-")[1]) % 2 === 0 && ++asked === 3 ? Promise.reject(new Error("the worker died")) : ask(battle, query));
    const run = await playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { options: { engine, config, generation: 1, policy_id: POLICY, client: failing, pool } }));
    expect(run.summary.committed_attempt).toBe(1);
    const generation = JSON.parse(readFileSync(join(out, "generation.json"), "utf8")) as { forfeits: number; forfeit_causes: Record<string, number>; games: { outcome: string; forfeit?: { cause: string } }[] };
    expect(generation.forfeits).toBe(1);
    expect(generation.forfeit_causes).toEqual({ crash: 1 });
    const record = JSON.parse(readFileSync(join(out, "league-run.json"), "utf8")) as { forfeits: number; played: number; native: { native_games: number } };
    expect(record.forfeits).toBe(1);
    // The routing decides what counts as native: a forfeited native game is still a routed one, and the shadow only checks the games played to an end.
    const plan = planGeneration(config, 1, poolShape(pool));
    const routed = Math.ceil(plan.length / 2);
    const counts = record.native as unknown as Record<string, number>;
    const n = (key: string): number => counts[key] as number;
    expect(n("native_games")).toBe(routed);
    expect(n("routed_games")).toBe(plan.length - routed);
    expect(n("shadow_games")).toBeLessThanOrEqual(routed - 1);
    expect(n("shadow_unadmitted_games")).toBeLessThanOrEqual(n("shadow_games"));
    expect(n("unadmitted_pair_games")).toBeLessThanOrEqual(n("native_games"));
  }, 300_000);

  it("hands back the events of an aborted generation: a canary, then a failed discard", async () => {
    const out = join(dir, "abort-canary");
    mkdirSync(out, { recursive: true });
    const backend = standIn(() => false);
    const forget = (): void => {
      throw new Error("the backend would not forget");
    };
    const failing = { ...backend, forget } as NativeBackend;
    const error = (await playNativeGeneration(input(out, newStanding(ledger), failing, { audit: { mode: "full", digest: async () => "0".repeat(64) } })).catch((e: unknown) => e)) as NativeGenerationAborted;
    expect(error).toBeInstanceOf(NativeGenerationAborted);
    expect(error.summary.aborted).toBe(true);
    expect(error.summary.discard_failed).toBe(true);
    expect(error.summary.events.map((e) => [e.kind, e.cause])).toEqual([["mode", "canary_failure"]]);
    expect(error.standing.mode).toBe("showdown");
  }, 300_000);

  it("hands back the revocations of a generation that was not committed within its attempts", async () => {
    const out = join(dir, "abort-exhausted");
    mkdirSync(out, { recursive: true });
    const error = (await playNativeGeneration(input(out, newStanding(ledger), standIn(() => true), { max_attempts: 1 })).catch((e: unknown) => e)) as NativeGenerationAborted;
    expect(error).toBeInstanceOf(NativeGenerationAborted);
    expect(error.summary.discard_failed).toBe(false);
    expect(error.summary.events.map((e) => e.kind)).toEqual(["ledger"]);
    expect(error.standing.ledger.revoked.length).toBeGreaterThan(0);
  }, 300_000);

  it("refuses an audit without its digest or a sampled audit without a stride", async () => {
    const out = join(dir, "bad-audit");
    await expect(playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { audit: { mode: "full" } }))).rejects.toThrow("digest");
    await expect(playNativeGeneration(input(out, newStanding(ledger), standIn(() => false), { audit: { mode: "sampled", digest: async () => "" } }))).rejects.toThrow("stride");
  });
});

const run = HAVE_NATIVE ? describe : describe.skip;
it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});
run("a generation whose routed games are played by the real native engine", () => {
  it("commits attempt 1: the shadow check finds the real engine's games equal to Showdown's replay of their choices", async () => {
    const out = join(dir, "real");
    mkdirSync(out, { recursive: true });
    const host = nativeHost({ engine, command: nativeCommand(), backend_commit: COMMIT, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns });
    try {
      const run = await playNativeGeneration(input(out, newStanding(ledger), host));
      expect(run.summary.committed_attempt).toBe(1);
      expect(run.summary.events).toEqual([]);
      const record = JSON.parse(readFileSync(join(out, "league-run.json"), "utf8")) as { native: Record<string, number> };
      expect(record.native.native_games).toBeGreaterThan(0);
      expect(record.native.shadow_games).toBeGreaterThan(0);
      expect(record.native.divergences).toBe(0);
    } finally {
      await host.close();
    }
  }, 900_000);
});

export type { BattleStepOutput, GamePlan };
