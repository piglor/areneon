// Each Episode file of a native generation is read, and so verified, once: its writer reads the persisted bytes back through
// `readEpisodeObserved` and derives everything else (rows, audit, the training examples the stream is made of) from that result.
// The training pass and the batch-1 re-score use the examples the writer spooled, not the Episode again.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

const reads = vi.hoisted(() => ({ byPath: new Map<string, number>() }));
vi.mock("node:fs", async (original) => {
  const real = await original<typeof import("node:fs")>();
  const readFileSync = ((path: unknown, ...rest: unknown[]) => {
    if (typeof path === "string" && /\/attempts\/\d+\/episodes\/[0-9a-f]{64}\.json$/.test(path)) reads.byPath.set(path, (reads.byPath.get(path) ?? 0) + 1);
    return (real.readFileSync as (...args: unknown[]) => unknown)(path, ...rest);
  }) as typeof real.readFileSync;
  return { ...real, readFileSync, default: { ...real, readFileSync } };
});

import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding } from "@areneon/native-engine-bridge";
import { actorRule, GOLDEN_FORMAT, loadEngine, type PolicyClient, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import type { RescoreWorker } from "../src/native-rescore.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8")) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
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
  evaluate: (_battle, query) => Promise.resolve({ prior_ppm: priorOf(query), value_ppm: 0 }) as never,
});
const standIn = (): NativeBackend => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  return nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
};

describe("a native generation with the batch-1 re-score", () => {
  it("reads each Episode file once: the writer's check of the persisted bytes is the only read, and no scratch spool is left in the generation", async () => {
    const out = join(dir, "once");
    mkdirSync(out, { recursive: true });
    reads.byPath.clear();
    const run = await playNativeGeneration({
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
    } as never);
    expect(run.summary.rescore?.sampled).toBeGreaterThan(0);
    expect(reads.byPath.size).toBeGreaterThan(0);
    expect(existsSync(join(out, "spool"))).toBe(false);
    expect([...reads.byPath.values()].filter((count) => count !== 1)).toEqual([]);
  }, 300_000);
});
