// The native probe router wired into native play (M-B item PC of #1539). A small native generation (the pinned Showdown stands in for the
// native battle engine, as in `native-features.test.ts`) is played three ways: with the pinned probe alone, with the router over a native
// stand-in that answers as the pinned probe does (a ledger admitting every entity the games ask about, and one admitting half of them), and,
// when the built `ninjask-probe` is there (`ARENEON_NINJASK_PROBE`, `ARENEON_NINJASK_DATA`; required in the `ninjask` CI job), with the real
// process over the committed probe ledger. The rows the games leave (the play-time sidecars) must be byte-equal in every way, and equal to the
// post-game recompute the sidecar check uses. Known limit: until the probe-outcome/1 fold note comes from the native side (#1612 step 2), it
// comes from the pinned bridge; probe-damage/1 (used here) has no such note.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { addItem, admissionLines, buildLedger, freshSeed, mechanicsEntities, MIN_FRESH_ITEMS, N_EXERCISED, newTally } from "@areneon/differential";
import { actorRule, batchRunnerOf, type BatchRunner, type Engine, featureSetup, GOLDEN_FORMAT, jcs, loadEngine, mechanicsQueryHash, type NativeGameRecord, type NativeProbeBackend, type NativeTools, type ParsedMechanicsQuery, type PokemonSet, type PolicyClient, queryFacts, readTrainingRunConfig, runBattle, type Settled, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { type GamePlan, type GenerationOptions, playEntries } from "../../showdown-bridge/src/league-generation.ts";
import { decisionObservations } from "../../showdown-bridge/src/episode-io.ts";
import { readFeatureRows } from "../../showdown-bridge/src/feature-recompute.ts";
import { episodeFeatureRows } from "../../showdown-bridge/src/training-loader.ts";
import { defaultProbeBackend, probeStatsLine } from "../src/native-run.ts";
import { nativeProbeRoute, type NativeProbeRoute, readProbeLedger } from "../src/native-probe-route.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

// The post-game pass is a no-op here: every rows file this test finds was left by the game itself.
vi.mock("../../showdown-bridge/src/feature-recompute.ts", async (original) => ({ ...(await original<typeof import("../../showdown-bridge/src/feature-recompute.ts")>()), writeFeatureRows: () => Promise.resolve(0) }));

const engine: Engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const tiny = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; model: { encoder: { options?: unknown } } };
const POLICY = `policy:${"c".repeat(64)}`;
const SET = "probe-damage/1";
const PROBE = process.env.ARENEON_NINJASK_PROBE;
const DATA = process.env.ARENEON_NINJASK_DATA;
const REQUIRED = process.env.ARENEON_REQUIRE_NINJASK === "1";
const withBinary = it.skipIf((PROBE === undefined || DATA === undefined) && !REQUIRED);

function featured(games: number) {
  const raw = structuredClone(tiny);
  raw.generation = { ...raw.generation, games, baseline_games: [] };
  const set = (hash: string): void => void (raw.model.encoder.options = { candidate_features: { feature_set: SET, feature_set_hash: hash } });
  set("0".repeat(64));
  let hash = "";
  try {
    featureSetup(engine, readTrainingRunConfig(raw));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  set(hash);
  const config = readTrainingRunConfig(raw);
  return { config, hash, configs: (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs };
}
const base = featured(2);

const client = (): PolicyClient & { beginGame: () => Promise<void>; featureSet: { feature_set: string; feature_set_hash: string } } => ({
  beginGame: () => Promise.resolve(),
  featureSet: { feature_set: SET, feature_set_hash: base.hash },
  ask(_battle, query) {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
  },
});

let dir: string;
let pool: TrainingPool;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-native-probe-wiring-"));
  pool = trainingTeamPool(engine, base.config.generation.excluded_abilities);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** Play every game on the stand-in native engine with `probe_batch`; returns where the rows sidecars are and what the probe was asked. */
async function play(name: string, probe_batch: NonNullable<GenerationOptions["probe_batch"]>): Promise<{ out: string; hashes: string[] }> {
  const out = join(dir, name);
  mkdirSync(join(out, "episodes"), { recursive: true });
  async function* standIn(entries: readonly GamePlan[], tools: NativeTools): AsyncGenerator<NativeGameRecord> {
    for (const entry of entries) {
      const actors = await tools.actors(entry);
      const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as PokemonSet[], p2: pool.teams[entry.teams.p2] as PokemonSet[] }, actors, maxTurns: base.config.generation.max_turns });
      yield { plan_index: entry.game, seed: record.seed, attempt: 1, ledger_hash: "0".repeat(64), team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 }, channels: structuredClone(record.channels), team_hashes: { ...record.team_hashes }, request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) }, choices: structuredClone(record.choices), decisions: [], winner: record.winner, turns: record.turns };
    }
  }
  const entries = await playEntries({ engine, config: base.config, generation: 1, policy_id: POLICY, routed_policy_id: `policy:${"d".repeat(64)}`, client: client(), pool, episodes_dir: join(out, "episodes"), features: base.configs, features_dir: join(out, "rows"), probe_batch, native: { route: (plan) => new Set(plan.map((e) => e.game)), play: standIn, writers: 1 } });
  return { out, hashes: entries.flatMap((entry) => entry.stored ?? []).filter((ref) => ref.behaviour_policy_id === POLICY).map(({ hash }) => hash).sort() };
}

const sidecars = (out: string, hashes: readonly string[]): string[] => hashes.map((hash) => readFileSync(join(out, "rows", `${hash}.rows.json`), "utf8"));

/** Every sidecar of a play equals the post-game recompute of its Episode (the check the sidecar test makes), and there is something to compare. */
async function equalsRecompute(played: { out: string; hashes: string[] }): Promise<void> {
  expect(readdirSync(join(played.out, "rows")).sort()).toEqual(played.hashes.map((hash) => `${hash}.rows.json`));
  const reader = readFeatureRows(engine, base.configs, join(played.out, "rows"));
  let withRows = 0;
  for (const hash of played.hashes) {
    const episode = JSON.parse(readFileSync(join(played.out, "episodes", `${hash}.json`), "utf8"));
    const seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
    const sidecar = reader(hash, seqs);
    const recomputed = await episodeFeatureRows(episode, hash, { engine, configs: base.configs });
    expect(jcs(sidecar as never)).toBe(jcs(recomputed as never));
    withRows += (sidecar ?? []).filter((row) => row.rows.length > 0).length;
  }
  expect(withRows).toBeGreaterThan(0);
}

/** The pinned-only reference play, and the queries (with their entity lists) the games asked. */
const asked = new Map<string, { query: ParsedMechanicsQuery; entities: string[] }>();
let reference: { out: string; hashes: string[] };
beforeAll(async () => {
  const facts = queryFacts(engine);
  reference = await play("pinned", (e, configs) => {
    const real = batchRunnerOf(e, configs);
    return { configs: real.configs, batch: (queries) => (queries.forEach((query) => asked.set(mechanicsQueryHash(query), { query, entities: mechanicsEntities(facts.describe(query)) })), real.batch(queries)) };
  });
}, 600_000);

/** A probe ledger over a fake backend (format 1, commit b*40) admitting exactly the entity lists of `lists`. */
function ledgerFor(lists: readonly string[][], backend_commit: string = "b".repeat(40)) {
  const backend = { kind: "native-probe", backend_format: 1, backend_commit };
  const tally = newTally({ id: "fresh-x", kind: "fresh", seed: freshSeed(backend), pool: "9".repeat(64) });
  let items = 0;
  for (const entities of [...lists, ["filler:item"]]) {
    const count = entities[0] === "filler:item" ? Math.max(0, MIN_FRESH_ITEMS["mechanics-query"] - items) : N_EXERCISED;
    for (let k = 0; k < count; k++) addItem(tally, { position: items, key: String(items++), entities: [...entities].sort(), exercised: [...entities].sort(), difference: null });
  }
  return buildLedger({ level: "mechanics-query", backend, showdown_commit: engine.commit, tallies: [tally] });
}

/** A native stand-in that answers every query it is given as the pinned probe does, and counts what it was asked and closed. */
function standInNative(): { backend: NativeProbeBackend; seen: string[]; closed: () => number } {
  const pinned: BatchRunner = batchRunnerOf(engine, base.configs).batch;
  const seen: string[] = [];
  let closed = 0;
  const backend = { id: "stand-in", backend_format: 1, backend_commit: "b".repeat(40), counts: { frames: 0, restarts: 0 }, close: () => void (closed += 1), run: (batch: readonly ParsedMechanicsQuery[]): Settled[] => (batch.forEach((q) => seen.push(mechanicsQueryHash(q))), pinned(batch)) } as unknown as NativeProbeBackend;
  return { backend, seen, closed: () => closed };
}

describe("a native generation answered through the ledger router", () => {
  it("has queries to route (the reference play asked the probe) and its sidecars equal the post-game recompute", async () => {
    expect(asked.size).toBeGreaterThan(0);
    await equalsRecompute(reference);
  }, 600_000);

  it("gives the pinned-only rows byte for byte when the native stand-in answers every query, and the rows equal the recompute", async () => {
    const native = standInNative();
    const entries = [...asked.values()];
    const ledger = readProbeLedger(admissionLines(ledgerFor(entries.map((e) => e.entities))), engine, native.backend);
    const route = nativeProbeRoute({ native: native.backend, ledger });
    const played = await play("routed-all", route.probe_batch);
    expect(played.hashes).toEqual(reference.hashes);
    expect(sidecars(played.out, played.hashes)).toEqual(sidecars(reference.out, reference.hashes));
    await equalsRecompute(played);
    const summary = route.summary();
    expect(summary.native).toBeGreaterThan(0);
    expect(summary.ledger_routed).toBe(0);
    // Every query the native side was sent counts once as native (a query repeated in another batch is sent and counted again).
    expect(native.seen.length).toBe(summary.native);
    expect(new Set(native.seen).size).toBeGreaterThan(0);
    // The stats line a run logs: the share answered natively.
    expect(JSON.parse(probeStatsLine(route).slice("native probe: ".length))).toMatchObject({ queries: summary.queries, native: summary.native, ledger_routed: 0, abstained: 0, frames: 0, restarts: 0 });
  }, 600_000);

  it("gives the same rows with a ledger that admits only some of the entities, and never asks the native side the rest (negative control)", async () => {
    const native = standInNative();
    const entries = [...asked.values()];
    const admitted = entries.filter((_, i) => i % 2 === 0);
    const ledger = readProbeLedger(admissionLines(ledgerFor(admitted.map((e) => e.entities))), engine, native.backend);
    const route = nativeProbeRoute({ native: native.backend, ledger });
    const played = await play("routed-half", route.probe_batch);
    expect(sidecars(played.out, played.hashes)).toEqual(sidecars(reference.out, reference.hashes));
    await equalsRecompute(played);
    const summary = route.summary();
    expect(summary.native).toBeGreaterThan(0);
    expect(summary.ledger_routed).toBeGreaterThan(0);
    // A query with an entity the ledger does not admit never reached the native stand-in.
    const known = new Set(admitted.flatMap((a) => a.entities));
    const untouched = [...asked].filter(([, entry]) => entry.entities.some((entity) => !known.has(entity)));
    expect(untouched.length).toBeGreaterThan(0);
    for (const [key] of untouched) expect(native.seen).not.toContain(key);
  }, 600_000);

  it("is the pinned probe's alone with a ledger that admits nothing", async () => {
    const native = standInNative();
    const route = nativeProbeRoute({ native: native.backend, ledger: readProbeLedger(admissionLines(ledgerFor([])), engine, native.backend) });
    const played = await play("routed-none", route.probe_batch);
    expect(sidecars(played.out, played.hashes)).toEqual(sidecars(reference.out, reference.hashes));
    expect(native.seen).toEqual([]);
    expect(route.summary().native).toBe(0);
  }, 600_000);

  withBinary("with the real ninjask-probe over a ledger that admits every entity asked: rows equal the pinned-only rows", async () => {
    const native = defaultProbeBackend(engine, base.config);
    let route: NativeProbeRoute | undefined;
    try {
      // The committed probe ledger is history of the pins before #1636 (the live pins refuse it): a ledger at the live pins admits every entity asked.
      const text = admissionLines(ledgerFor([...asked.values()].map((e) => e.entities), native.backend_commit));
      route = nativeProbeRoute({ native, ledger: readProbeLedger(text, engine, native) });
      const played = await play("routed-real", route.probe_batch);
      expect(played.hashes).toEqual(reference.hashes);
      expect(sidecars(played.out, played.hashes)).toEqual(sidecars(reference.out, reference.hashes));
      await equalsRecompute(played);
      const summary = route.summary();
      expect(summary.queries).toBeGreaterThan(0);
      console.log(`native probe share (real binary): ${probeStatsLine(route)}`);
    } finally {
      native.close();
    }
  }, 600_000);
});
