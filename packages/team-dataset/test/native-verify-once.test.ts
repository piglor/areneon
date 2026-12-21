// Each Episode file of a native generation is read, and so verified, once: its writer reads the persisted bytes back through
// `readEpisodeObserved` and derives everything else (rows, audit, the training examples the stream is made of) from that result.
// The training pass and the batch-1 re-score use the examples the writer spooled, not the Episode again.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

const reads = vi.hoisted(() => ({ byPath: new Map<string, number>() }));
// The writer reads the persisted bytes back through the promise API; the synchronous readers are counted as well.
vi.mock("node:fs/promises", async (original) => {
  const real = await original<typeof import("node:fs/promises")>();
  const readFile = ((path: unknown, ...rest: unknown[]) => {
    if (typeof path === "string" && /\/episodes\/[0-9a-f]{64}\.json$/.test(path)) reads.byPath.set(path, (reads.byPath.get(path) ?? 0) + 1);
    return (real.readFile as (...args: unknown[]) => unknown)(path, ...rest);
  }) as typeof real.readFile;
  return { ...real, readFile, default: { ...real, readFile } };
});
vi.mock("node:fs", async (original) => {
  const real = await original<typeof import("node:fs")>();
  const readFileSync = ((path: unknown, ...rest: unknown[]) => {
    if (typeof path === "string" && /\/episodes\/[0-9a-f]{64}\.json$/.test(path)) reads.byPath.set(path, (reads.byPath.get(path) ?? 0) + 1);
    return (real.readFileSync as (...args: unknown[]) => unknown)(path, ...rest);
  }) as typeof real.readFileSync;
  return { ...real, readFileSync, default: { ...real, readFileSync } };
});

import { newStanding } from "@areneon/native-engine-bridge";
import { actorRule, GOLDEN_FORMAT, loadEngine, type PolicyClient, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { type RescoreWorker, rescoreAttempt } from "../src/native-rescore.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
let pool: TrainingPool;
let dir: string;
let ledger: ReturnType<typeof ledgerOf>;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-verify-once-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const answer = (query: Parameters<PolicyClient["ask"]>[1]) => {
  const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
  const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
  return { schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never;
};
const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({ beginGame: () => Promise.resolve(), ask: (_battle, query) => Promise.resolve(answer(query)) });
const priorOf = (query: Parameters<PolicyClient["ask"]>[1]): number[] => {
  const n = query.candidates.length;
  const total = (n * (n + 1)) / 2;
  const ppm = Array.from({ length: n }, (_, i) => Math.floor(((i + 1) * 1_000_000) / total));
  ppm[0] = (ppm[0] as number) + 1_000_000 - ppm.reduce((a, b) => a + b, 0);
  return ppm;
};
const worker = (): RescoreWorker => ({
  start: () => Promise.resolve(),
  close: () => Promise.resolve(),
  ask: (_battle, query) => Promise.resolve(answer(query)) as never,
  // One forward answers both, as the play did: the prior and the action the sampling draw takes.
  evaluate: (_battle, query) => {
    const pick = (query.sampling as unknown as { pick: Record<string, unknown> }).pick;
    const found = answer({ ...query, sampling: { kind: "sample", ...pick } } as never) as unknown as { choice: string };
    return Promise.resolve({ identity: query.identity, prior_ppm: priorOf(query), value_ppm: 0, choice: found.choice }) as never;
  },
});
const standIn = (): NativeBackend => {
  const real = showdownBattleBackend(engine) as unknown as ReturnType<NonNullable<Parameters<typeof nativeHost>[0]["natural"]>>;
  return nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
};

const generation = (out: string, change: Record<string, unknown> = {}) =>
  playNativeGeneration({
    options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
    routed_policy_id: ROUTED,
    out,
    standing: newStanding(ledger),
    backend: standIn(),
    forms: { forms: [] } as never,
    classes,
    writers: 2,
    now: () => 1_800_000_000,
    route: (plan: readonly { game: number }[]) => new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game)),
    entities: () => TEAM,
    rescore: { worker, played: (decisions: { key: string; query: Parameters<PolicyClient["ask"]>[1] }[]) => new Map(decisions.map(({ key, query }) => [key, priorOf(query)])) },
    ...change,
  } as never);
const trained = (out: string): string[] =>
  readdirSync(join(out, "episodes")).filter((name) => {
    const policy = (JSON.parse(readFileSync(join(out, "episodes", name), "utf8")) as { provenance: { behaviour_policy_id: string } }).provenance.behaviour_policy_id;
    return policy === POLICY || policy === ROUTED;
  }).map((name) => name.replace(/\.json$/, ""));
const readsOf = (hash: string): number => [...reads.byPath].filter(([path]) => path.includes("/attempts/") && path.endsWith(`/${hash}.json`)).reduce((n, [, count]) => n + count, 0);

describe("a native generation with the batch-1 re-score", () => {
  it("reads each Episode file once: the writer's check of the persisted bytes is the only read, and no scratch spool is left in the generation", async () => {
    const out = join(dir, "once");
    mkdirSync(out, { recursive: true });
    reads.byPath.clear();
    const run = await generation(out);
    expect(run.summary.rescore?.sampled).toBeGreaterThan(0);
    expect(existsSync(join(out, "spool"))).toBe(false);
    const hashes = trained(out);
    expect(hashes.length).toBeGreaterThan(0);
    // Every Episode the trained policies played was read (so none went unchecked) and read once (so none was checked twice).
    expect(hashes.map(readsOf).filter((count) => count !== 1)).toEqual([]);
  }, 300_000);

  it("does not trust a spool file a killed run left: the attempt's spool is removed before its play", async () => {
    const first = join(dir, "stale-first");
    mkdirSync(first, { recursive: true });
    await generation(first, { route: () => new Set<number>() });
    const reference = readFileSync(join(first, "stream.jsonl"), "utf8");
    const second = join(dir, "stale-second");
    const stale = join(second, "attempts", "1", "spool");
    mkdirSync(stale, { recursive: true });
    for (const hash of trained(first)) writeFileSync(join(stale, `${hash}.jsonl`), '{"format":"training-spool/1","episode_hash":"x","setup":"y"}\n');
    await generation(second, { route: () => new Set<number>() });
    expect(readFileSync(join(second, "stream.jsonl"), "utf8")).toBe(reference);
  }, 300_000);

  it("reads and verifies an Episode once when the result it scores has no seats (a hand-built one)", async () => {
    const out = join(dir, "by-hand");
    mkdirSync(out, { recursive: true });
    await generation(out, { rescore: undefined });
    const policyOnes = readdirSync(join(out, "episodes")).map((name) => name.replace(/\.json$/, "")).filter((hash) => (JSON.parse(readFileSync(join(out, "episodes", `${hash}.json`), "utf8")) as { provenance: { behaviour_policy_id: string } }).provenance.behaviour_policy_id === POLICY);
    expect(policyOnes.length).toBeGreaterThan(0);
    reads.byPath.clear();
    const written = { games: policyOnes.map((hash, i) => ({ plan_index: i, stored: [{ hash, behaviour_policy_id: POLICY }] })), audit: { checked: 0, mismatched: [] } };
    const seen = await rescoreAttempt({ attempt: 1, bound_ppm: 500, played: (decisions: { key: string; query: Parameters<PolicyClient["ask"]>[1] }[]) => new Map(decisions.map(({ key, query }) => [key, priorOf(query)])), dir: out, engine, pool, policy_id: POLICY, written, seeds: new Map(policyOnes.map((_, i) => [i, "seed"])), worker } as never);
    expect(seen.sampled).toBeGreaterThan(0);
    const counts = policyOnes.map((hash) => [...reads.byPath].filter(([path]) => path.endsWith(`/${hash}.json`)).reduce((n, [, count]) => n + count, 0));
    expect(counts.filter((count) => count !== 1)).toEqual([]);
  }, 300_000);
});
