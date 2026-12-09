// The Python driver's native runner (N7 S7f): the standing it is handed becomes a resumed standing, and the generation is played into `out`.
// With the pool's entities not admitted by the test ledger every game is routed to Showdown, which exercises the whole path (resume, routing,
// attempt, commit, record) without the native engine; the games the native engine plays are in `native-generation.test.ts`.
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { actorRule, batchRunnerOf, featureSetup, loadEngine, type PolicyClient, readTrainingRunConfig, trainingTeamPool } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { poolHash } from "../src/differential-battle.ts";
import { BACKEND, ledgerOf, entitiesOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { NativeRunError, nativeGenerationRunner, nativeRunnerWith, nowSeconds } from "../src/native-run.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8")) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const withBackend = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const without = readTrainingRunConfig(raw);
const client = {
  beginGame: () => Promise.resolve(),
  ask(_battle: unknown, query: { identity: unknown; policy_id: string; candidates: { choice: string; pending: boolean }[] }) {
    return Promise.resolve({ schema_version: 1, identity: query.identity, choice: actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: [] }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" });
  },
} as unknown as PolicyClient as never;
const dirs: string[] = [];
afterEach(() => {
  vi.unstubAllEnvs();
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});
const context = (config: typeof withBackend, out: string) => { const pool = trainingTeamPool(engine, config.generation.excluded_abilities); return ({
  engine,
  config,
  generation: 1,
  policy_id: `policy:${"c".repeat(64)}`,
  routed_policy_id: `policy:${"d".repeat(64)}`,
  client,
  pool,
  out,
  state: { ledger: ledgerOf([{ count: 60, entities: entitiesOf(traceNamed("x")) }], poolHash(pool)), routing: { routing_format: 1, tier: "provisional", experiment_arm: false }, events: [], committed: [], journaled: [], last_committed: 0 },
}); };

describe("the native generation runner", () => {
  it("refuses a config with no native backend and a missing module", async () => {
    await expect(nativeGenerationRunner(context(without as never, "x"))).rejects.toThrow(NativeRunError);
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "");
    await expect(nativeGenerationRunner(context(withBackend, "x"))).rejects.toThrow("ARENEON_NINJASK_PYTHON");
  });
  it("rebuilds the ledger in force from a kept delta before the module is needed, and reads the clock in whole seconds", async () => {
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "");
    const base = context(withBackend, "x");
    const state = { ...base.state, ledger_delta: { corpora: [], entities: [], revoked: [], pairs_removed: [] } };
    await expect(nativeGenerationRunner({ ...base, state } as never)).rejects.toThrow("ARENEON_NINJASK_PYTHON");
    await expect(nativeGenerationRunner({ ...base, state: { ...base.state, ledger_delta: null } } as never)).rejects.toThrow("ARENEON_NINJASK_PYTHON");
    expect(Number.isInteger(nowSeconds())).toBe(true);
    expect(Math.abs(nowSeconds() - Date.now() / 1000)).toBeLessThan(2);
  });
  it("plays a generation whose games are all routed to Showdown and hands back the summary", async () => {
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "python3");
    vi.stubEnv("ARENEON_NINJASK_PYTHONPATH", "/nowhere");
    vi.stubEnv("ARENEON_NINJASK_DATA", "/nowhere");
    const out = mkdtempSync(join(tmpdir(), "areneon-native-run-"));
    dirs.push(out);
    const ran = await nativeGenerationRunner(context(withBackend, out));
    expect(ran.examples).toBeGreaterThan(0);
    const summary = ran.summary as { committed_attempt: number; native: { native_games: number }; history: unknown; events: unknown[] };
    expect(summary.committed_attempt).toBe(1);
    expect(summary.native.native_games).toBe(0);
    expect(summary.history).toBeNull();
    expect(summary.events).toEqual([]);
    void BACKEND;
  }, 300_000);

  it("carries the candidate features, the seam's statistics hook and a probe batch into the generation it plays", async () => {
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "python3");
    vi.stubEnv("ARENEON_NINJASK_PYTHONPATH", "/nowhere");
    vi.stubEnv("ARENEON_NINJASK_DATA", "/nowhere");
    const out = mkdtempSync(join(tmpdir(), "areneon-native-run-features-"));
    dirs.push(out);
    const encoder = (raw as unknown as { model: { encoder: object } }).model.encoder;
    const named = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: object }).model, encoder: { ...encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
    let hash = "";
    try {
      featureSetup(engine, named("0".repeat(64)));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const config = named(hash);
    const features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const worker = Object.assign({}, client, { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } }) as never;
    const asked: number[] = [];
    const runner = nativeRunnerWith({ probe_batch: (e, configs) => (asked.push(1), batchRunnerOf(e, configs)) });
    const ran = await runner({ ...context(config as typeof withBackend, out), client: worker, features, seam: { on_seam_stats: () => undefined } } as never);
    expect(ran.examples).toBeGreaterThan(0);
    const examples = readFileSync(join(out, "stream.jsonl"), "utf8").trim().split("\n").map((line) => JSON.parse(line) as { candidate_features?: { feature_set_hash: string } });
    expect(examples.every((example) => example.candidate_features?.feature_set_hash === hash)).toBe(true);
  }, 300_000);
});
