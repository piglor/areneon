// The Python driver's native runner (N7 S7f): the standing it is handed becomes a resumed standing, and the generation is played into `out`.
// With the pool's entities not admitted by the test ledger every game is routed to Showdown, which exercises the whole path (resume, routing,
// attempt, commit, record) without the native engine; the games the native engine plays are in `native-generation.test.ts`.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { AdmissionError, addItem, admissionHash, readBackendAdmission, admissionLines, buildLedger, freshSeed, MIN_FRESH_ITEMS, newTally } from "@areneon/differential";
import { actorRule, batchRunnerOf, type NativeProbeBackend, PINNED_NINJASK_COMMIT, featureSetup, loadEngine, type PolicyClient, readTrainingRunConfig, trainingTeamPool } from "@areneon/showdown-bridge";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { resumeStanding } from "@areneon/native-engine-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { poolHash } from "../src/differential-battle.ts";
import { BACKEND, ledgerOf, entitiesOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { scriptedHost } from "./support/fake-wave-host.ts";
import { requestOf, selfEntry } from "./support/wave-pool.ts";
import { WaveCounters } from "../src/native-wave-counters.ts";
import { threadBudget } from "../src/native-wave-budget.ts";
import type { DigestPort } from "../src/native-audit-port.ts";
import { forgetRoot, keeper, readRootOnce, unitDevices, unitsHost, DEFAULT_RINV_CACHE, NativeRunError, nativeGenerationRunner, nativeRunnerWith, defaultWaveHost, defaultRunHost, rinvCacheArguments, waveSummary, waveSampling, addRowsSeen, auditedSeat, nowSeconds, probeStatsLine } from "../src/native-run.ts";
import { activeFormatSample, battleBackendOf, type ShareOrder } from "@areneon/showdown-bridge";
import { ownNativeOrder } from "../src/native-share.ts";
import type { PlayUnits, UnitsGeneration } from "../src/native-units.ts";
import { localExchange } from "../src/share-exchange.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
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
/** The checkpoints a generation of these tests is played with. */
const PAIR = { run_dir: "/the/run", preview: "a".repeat(64), battle: "b".repeat(64) };
const context = (config: typeof withBackend, out: string) => { const pool = trainingTeamPool(engine, config.generation.excluded_abilities); return ({
  engine,
  config,
  generation: 1,
  pair: PAIR,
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
    const battle = { kind: "battle-native", backend_format: 1, backend_commit: "1".repeat(40), admission_hash: "a".repeat(64), routing_format: 2, tier: "full" };
    const probe = { kind: "probe-native", backend_format: 1, backend_commit: "1".repeat(40), admission_hash: "b".repeat(64) };
    const named = { ...(without as object), generation: { ...(without as { generation: object }).generation, backends: [battle, probe] } };
    await expect(nativeGenerationRunner(context(named as never, "x"))).rejects.toThrow("names a native probe, which only a native wave serves");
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

  it("spreads the routed games over the peers as well, and the training set is the same as with one worker", async () => {
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "python3");
    vi.stubEnv("ARENEON_NINJASK_PYTHONPATH", "/nowhere");
    vi.stubEnv("ARENEON_NINJASK_DATA", "/nowhere");
    const counted = () => {
      const begun = { count: 0 };
      const worker = Object.assign({}, client, { beginGame: () => (begun.count++, Promise.resolve()) }) as never;
      return { begun, worker };
    };
    const play = async (peers: ReturnType<typeof counted>[]) => {
      const out = mkdtempSync(join(tmpdir(), "areneon-native-run-peers-"));
      dirs.push(out);
      const first = counted();
      const ran = await nativeGenerationRunner({ ...context(withBackend, out), client: first.worker, ...(peers.length === 0 ? {} : { peers: peers.map((peer) => peer.worker) }) } as never);
      const episodes = existsSync(join(out, "episodes")) ? readdirSync(join(out, "episodes")).sort() : [];
      return { ran, first: first.begun.count, episodes };
    };
    const one = await play([]);
    const peers = [counted(), counted(), counted()];
    const many = await play(peers);
    expect(many.ran.training_set_hash).toBe(one.ran.training_set_hash);
    expect(many.ran.examples).toBe(one.ran.examples);
    expect(many.episodes).toEqual(one.episodes);
    expect(peers.every((peer) => peer.begun.count > 0)).toBe(true);
    expect(many.first).toBeLessThanOrEqual(one.first); // a worker is started afresh only while none of its games runs
  }, 600_000);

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


/** A probe ledger over the fake backend (format 1, commit b*40) that admits nothing a query holds: every query is the pinned probe's. */
const FAKE_BACKEND = { kind: "native-probe", backend_format: 1, backend_commit: "b".repeat(40) };
function emptyProbeLedger() {
  const tally = newTally({ id: "fresh-x", kind: "fresh", seed: freshSeed(FAKE_BACKEND), pool: "9".repeat(64) });
  for (let k = 0; k < MIN_FRESH_ITEMS["mechanics-query"]; k++) addItem(tally, { position: k, key: String(k), entities: ["filler:item"], exercised: ["filler:item"], difference: null });
  return buildLedger({ level: "mechanics-query", backend: FAKE_BACKEND, showdown_commit: engine.commit, tallies: [tally] });
}

describe("the native probe router in the native generation runner (M-B PC)", () => {
  /** A native probe stand-in that counts how often it is closed and answers every query as an abstention. */
  const fakeBackend = (): { backend: NativeProbeBackend; closed: () => number } => {
    let closed = 0;
    const backend = { id: "fake", backend_format: 1, backend_commit: "b".repeat(40), counts: { frames: 3, restarts: 1 }, close: () => void (closed += 1), run: () => [] } as unknown as NativeProbeBackend;
    return { backend, closed: () => closed };
  };
  const featured = () => {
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
    return { config, features, worker: Object.assign({}, client, { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } }) as never };
  };
  const setup = () => {
    vi.stubEnv("ARENEON_NINJASK_PYTHON", "python3");
    vi.stubEnv("ARENEON_NINJASK_PYTHONPATH", "/nowhere");
    vi.stubEnv("ARENEON_NINJASK_DATA", "/nowhere");
    const out = mkdtempSync(join(tmpdir(), "areneon-native-run-router-"));
    dirs.push(out);
    const ledgerFile = join(out, "probe-ledger.jsonl");
    const ledger = emptyProbeLedger();
    writeFileSync(ledgerFile, admissionLines(ledger));
    return { out, ledgerFile, ledger };
  };

  it("builds the backend, routes through the ledger, logs the generation's share and closes the backend once", async () => {
    const { out, ledgerFile, ledger } = setup();
    const { config, features, worker } = featured();
    const fake = fakeBackend();
    const lines: string[] = [];
    const built: unknown[] = [];
    const runner = nativeRunnerWith({ probe_backend: (e, c) => (built.push([e.commit, c.format_id]), fake.backend), log: (line) => void lines.push(line) });
    const ran = await runner({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: ledgerFile, admission_hash: admissionHash(ledger) } } as never);
    expect(ran.examples).toBeGreaterThan(0);
    expect(built).toEqual([[engine.commit, config.format_id]]);
    expect(fake.closed()).toBe(1);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatch(/^native probe: \{/);
    const stats = JSON.parse((lines[0] as string).slice("native probe: ".length)) as { queries: number; native: number; ledger_routed: number; abstained: number; frames: number; restarts: number; by_reason: Record<string, number> };
    expect(stats).toMatchObject({ native: 0, abstained: 0, frames: 3, restarts: 1 });
    // Every game of this stand-in generation is routed to Showdown, which asks no probe query through the router: the counts are zero here; the games the native seat plays are in native-probe-wiring.test.ts.
    expect(stats).toMatchObject({ queries: 0, ledger_routed: 0, by_reason: {} });
    // The probe-rows shadow's counts ride on the same line (M-B PD): no native game here, so nothing was sampled.
    expect(stats).toMatchObject({ rows_shadow: { games: 0, episodes: 0, rows: 0, without_sidecar: 0, differences: 0 } });
    // The router and its share are operational: the summary the driver stores says nothing of them.
    expect(JSON.stringify(ran.summary)).not.toMatch(/native probe|ledger_routed/);
    expect((ran.summary as { tensor_audit: { mode: string } }).tensor_audit.mode).toBe("off");
  }, 300_000);

  it("closes the backend when the ledger is refused (a ledger of another admission hash), and plays nothing", async () => {
    const { out, ledgerFile } = setup();
    const { config, features, worker } = featured();
    const fake = fakeBackend();
    const runner = nativeRunnerWith({ probe_backend: () => fake.backend, log: () => undefined });
    await expect(runner({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: ledgerFile, admission_hash: "0".repeat(64) } } as never)).rejects.toThrow(/admission_hash differs/);
    expect(fake.closed()).toBe(1);
  }, 300_000);

  it("closes the backend and still logs when the generation fails", async () => {
    const { out, ledgerFile } = setup();
    const { config, features, worker } = featured();
    const fake = fakeBackend();
    const lines: string[] = [];
    const failing = Object.assign({}, worker, { ask: () => Promise.reject(new Error("the worker died")) }) as never;
    const runner = nativeRunnerWith({ probe_backend: () => fake.backend, log: (line) => void lines.push(line) });
    await expect(runner({ ...context(config as typeof withBackend, out), client: failing, features, native_probe: { ledger: ledgerFile } } as never)).rejects.toThrow();
    expect(fake.closed()).toBe(1);
    expect(lines).toHaveLength(1);
  }, 300_000);

  it("is the pinned probe's alone without the opt-in: no backend is built and nothing is logged", async () => {
    const { out } = setup();
    const { config, features, worker } = featured();
    const lines: string[] = [];
    const runner = nativeRunnerWith({ probe_backend: () => { throw new Error("must not be built"); }, log: (line) => void lines.push(line) });
    const ran = await runner({ ...context(config as typeof withBackend, out), client: worker, features } as never);
    expect(ran.examples).toBeGreaterThan(0);
    expect(lines).toEqual([]);
  }, 300_000);

  it("refuses the opt-in beside a probe_batch of the caller, and a ledger file that is missing", async () => {
    const { out, ledgerFile } = setup();
    const { config, features, worker } = featured();
    const fake = fakeBackend();
    const both = nativeRunnerWith({ probe_batch: (e, c) => batchRunnerOf(e, c), probe_backend: () => fake.backend });
    await expect(both({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: ledgerFile } } as never)).rejects.toThrow(NativeRunError);
    expect(fake.closed()).toBe(0);
    const missing = nativeRunnerWith({ probe_backend: () => fake.backend });
    await expect(missing({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: join(out, "nope.jsonl") } } as never)).rejects.toThrow(NativeRunError);
    expect(fake.closed()).toBe(0);
  }, 300_000);

  it("writes the stats line to stderr when no log port is given", async () => {
    const { out, ledgerFile } = setup();
    const { config, features, worker } = featured();
    const fake = fakeBackend();
    const write = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      await nativeRunnerWith({ probe_backend: () => fake.backend })({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: ledgerFile } } as never);
      const lines = write.mock.calls.map((call) => String(call[0])).filter((line) => line.startsWith("native probe: {"));
      expect(lines).toHaveLength(1);
      expect(lines[0]).toMatch(/\}\n$/);
    } finally {
      write.mockRestore();
    }
    expect(fake.closed()).toBe(1);
  }, 300_000);

  it("names what is missing for the real backend, and holds the probe binary to its build record before anything can start it", async () => {
    const { out, ledgerFile } = setup();
    const { config, features, worker } = featured();
    const run = () => nativeRunnerWith()({ ...context(config as typeof withBackend, out), client: worker, features, native_probe: { ledger: ledgerFile } } as never).catch((e: unknown) => e) as Promise<Error>;
    vi.stubEnv("ARENEON_NINJASK_PROBE", "");
    expect((await run()).message).toContain("ARENEON_NINJASK_PROBE");
    // A module root as `make ninjask` lays it out: <root>/target/release/ninjask-probe and <root>/build.json. The binary is a script that leaves a marker if it is ever started.
    const root = join(out, "ninjask");
    mkdirSync(join(root, "target", "release"), { recursive: true });
    const marker = join(root, "started");
    const bin = join(root, "target", "release", "ninjask-probe");
    writeFileSync(bin, `#!/bin/sh\ntouch ${marker}\n`, { mode: 0o755 });
    vi.stubEnv("ARENEON_NINJASK_PROBE", bin);
    vi.stubEnv("ARENEON_NINJASK_DATA", join(root, "data"));
    const record = (body: string): void => writeFileSync(join(root, "build.json"), body);
    expect((await run()).message).toMatch(/no build record/);
    record("not json");
    expect((await run()).message).toMatch(/no build record/);
    record(JSON.stringify({ fork_commit: "d".repeat(40), fork_clean: true }));
    expect((await run()).message).toMatch(/another commit than the pinned fork commit/);
    record(JSON.stringify({ fork_commit: PINNED_NINJASK_COMMIT, fork_clean: false }));
    expect((await run()).message).toMatch(/uncommitted changes/);
    record("null");
    expect((await run()).message).toMatch(/another commit/);
    expect(existsSync(marker)).toBe(false);
    // A clean build of the pinned commit passes the record; the ledger of the stand-in (another commit) is then refused, and the binary still never started.
    record(JSON.stringify({ fork_commit: PINNED_NINJASK_COMMIT, fork_clean: true }));
    expect((await run()).message).toMatch(/backend commit/);
    expect(existsSync(marker)).toBe(false);
  }, 300_000);

  it("logs the ten largest reasons, ties by name, with the backend's frames and restarts", () => {
    const by_reason = Object.fromEntries(Array.from({ length: 12 }, (_, i) => [`ledger:r${String(i).padStart(2, "0")}`, i < 2 ? 5 : 1]));
    const route = { drain: () => ({ native: 1, ledger_routed: 12, abstained: 0, queries: 13, distinct: 13, by_kind: {}, by_reason }), summary: () => ({ frames: 4, restarts: 2 }) } as never;
    const line = JSON.parse(probeStatsLine(route).slice("native probe: ".length)) as { by_reason: Record<string, number>; frames: number; restarts: number };
    expect(Object.keys(line.by_reason)).toEqual(["ledger:r00", "ledger:r01", "ledger:r02", "ledger:r03", "ledger:r04", "ledger:r05", "ledger:r06", "ledger:r07", "ledger:r08", "ledger:r09"]);
    expect(line).toMatchObject({ frames: 4, restarts: 2 });
  });

  it("sums the probe-rows shadow's attempts: a differing Episode is one difference", () => {
    const totals = { games: 0, episodes: 0, without_sidecar: 0, rows: 0, differences: 0, ms: 0 };
    addRowsSeen(totals, { attempt: 1, games: 3, episodes: 5, without_sidecar: 1, rows: 40, differences: [{ episode_hash: "a".repeat(64), request_seq: 4, index: 2 }], ms: 10 });
    addRowsSeen(totals, { attempt: 2, games: 2, episodes: 4, without_sidecar: 0, rows: 30, differences: [], ms: 5 });
    expect(totals).toEqual({ games: 5, episodes: 9, without_sidecar: 1, rows: 70, differences: 1, ms: 15 });
  });

  it("puts the probe-rows shadow's totals on the line: games sampled, rows compared, differences (M-B PD)", () => {
    const route = { drain: () => ({ native: 1, ledger_routed: 0, abstained: 0, queries: 1, distinct: 1, by_kind: {}, by_reason: {} }), summary: () => ({ frames: 0, restarts: 0 }) } as never;
    const rows = { games: 64, episodes: 100, without_sidecar: 3, rows: 4000, differences: 2, ms: 1234 };
    expect(JSON.parse(probeStatsLine(route, rows).slice("native probe: ".length))).toMatchObject({ rows_shadow: rows });
  });
});

describe("keeping a refused game", () => {
  it("names the run, the seats and the worker program that played", async () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-keeper-"));
    dirs.push(dir);
    const program = join(dir, "worker");
    writeFileSync(program, "the program");
    const said: string[] = [];
    const files: string[] = [];
    const stderr = vi.spyOn(process.stderr, "write").mockImplementation((text) => (said.push(String(text)), true));
    const base = context(withBackend, dir);
    const seen = { game: 4, cause: "refused_choice" as const, at: [{ player: "p1" as const, turn: 0, request_seq: 1, native: ["team 1"], choice: "team 1" }], choices: [] };
    const kept = async (name: string, env: Record<string, string>, change: object = {}): Promise<Record<string, unknown>> => {
      await keeper(base, "e".repeat(40), join(dir, name), env, (file) => void files.push(file))(seen, { ...selfEntry(4, { p1: 0, p2: 1 }), ...change } as never, 2);
      return JSON.parse(readFileSync(join(dir, name, readdirSync(join(dir, name))[0] as string), "utf8")) as Record<string, unknown>;
    };
    try {
      const module_sha256 = createHash("sha256").update("the program").digest("hex");
      expect(await kept("self", { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["service", "--worker-bin", program]) })).toMatchObject({ run_key: withBackend.seeds.run_key, generation: 1, attempt: 2, game: 4, backend_commit: "e".repeat(40), networks: { preview: PAIR.preview, battle: PAIR.battle }, seats: { p1: base.policy_id, p2: base.policy_id }, format_id: withBackend.format_id, module_sha256, team_hashes: { p1: base.pool.hashes[0], p2: base.pool.hashes[1] } });
      const baseline = await kept("baseline", { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["service", `--worker-bin=${program}`]) }, { opponent: { actor: "random-legal", policy_id: "random-legal@v1" }, policy_seat: "p2" });
      expect(baseline).toMatchObject({ seats: { p1: "random-legal@v1", p2: base.policy_id }, module_sha256 });
      expect(await kept("in-process", {})).toMatchObject({ module_sha256: null });
      expect(files).toEqual(["self", "baseline", "in-process"].map((name) => join(dir, name, readdirSync(join(dir, name))[0] as string)));
      expect(said.filter((line) => line.startsWith("ALERT native play: refused_choice in generation 1, attempt 2, game 4, p1"))).toHaveLength(3);
    } finally {
      stderr.mockRestore();
    }
  }, 60_000);
});

describe("the native wave runner (ADR-032 L5a)", () => {
  const ok = { ARENEON_NINJASK_PYTHON: "python3", ARENEON_NINJASK_PYTHONPATH: "/nowhere", ARENEON_NINJASK_DATA: "/nowhere" };
  const stub = (env: Record<string, string> = ok): void => Object.entries(env).forEach(([k, v]) => vi.stubEnv(k, v));
  /** A batch-1 worker that is never started by the stand-in host, which plays no game. */
  const idleBatch1 = () => ({ start: () => Promise.resolve(), close: () => Promise.resolve(), ask: () => Promise.reject(new Error("no decision to score")), evaluate: () => Promise.reject(new Error("no decision to score")) });
  const wave = (config: typeof withBackend, out: string, native_wave: { routed?: number; threads?: number; unit_threads?: number; workers?: number } = {}) => ({ ...context(config, out), native_wave, batch1: idleBatch1 });
  /** A digest port of the tensor audit that is never asked (the stand-in host plays no game) and counts its closes. */
  const closes: number[] = [];
  const auditPort = (): (() => DigestPort) => () => ({ digest: () => Promise.reject(new Error("no decision to audit")), close: () => (closes.push(1), Promise.resolve()) });
  const fakeHost = () => scriptedHost((request) => [{ kind: "sample", dt_ms: 2, live: 0, slots: 0, busy: true }, { kind: "done", games: request.entries.length }]);

  it("refuses a run the predicate refuses, naming the rules, before any host is started", async () => {
    stub();
    const made: unknown[] = [];
    const refused = { ...withBackend, generation: { ...withBackend.generation, search_labels: {} } } as never;
    await expect(nativeRunnerWith({ audit: auditPort(), wave_host: () => (made.push(1), fakeHost()) })(wave(refused, "x"))).rejects.toThrow(/generation.search_labels is refused for native-wave runs/);
    expect(made).toEqual([]);
  });

  it("refuses a wave generation that has no batch-1 worker for its re-score, before any host is started", async () => {
    stub();
    const made: unknown[] = [];
    const { batch1: _none, ...bare } = wave(withBackend, "x");
    await expect(nativeRunnerWith({ audit: auditPort(), wave_host: () => (made.push(1), fakeHost()) })(bare as never)).rejects.toThrow(/batch-1 worker/);
    expect(made).toEqual([]);
  });

  it("refuses the native probe router beside the wave: two engines' answers to one query", async () => {
    stub();
    const both = { ...wave(withBackend, "x"), native_probe: { ledger: "ledger.jsonl" } };
    await expect(nativeRunnerWith({ audit: auditPort(), wave_host: () => fakeHost() })(both)).rejects.toThrow(/native probe router/);
  });

  it("plays a run that names a native probe or reads damage rows only where a service of Rust workers was given its features file", async () => {
    stub();
    const probe = { kind: "probe-native", backend_format: 1, backend_commit: "0".repeat(40), admission_hash: "0".repeat(64) };
    const encoder = { ...withBackend.model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: "0".repeat(64) } } };
    const rows = { ...withBackend, generation: { ...withBackend.generation, backends: [...(withBackend.generation.backends ?? []), probe] }, model: { ...withBackend.model, encoder } } as never;
    const play = (native_wave?: { workers?: number }) => nativeRunnerWith({ audit: auditPort() })({ ...wave(rows, "x", native_wave), ...(native_wave === undefined ? { native_wave: undefined } : {}) } as never);
    await expect(play()).rejects.toThrow("which only a native wave serves");
    await expect(play({})).rejects.toThrow("only a native wave of Rust workers");
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify(["serve"]));
    await expect(play({ workers: 2 })).rejects.toThrow("its service command needs --features-config");
  });

  it("plays one share instead of the generation when the state asks for it, on Showdown without a wave host and natively only with one", async () => {
    stub();
    const environment = JSON.parse(readFileSync(root("fixtures/native-loop/inference-env-in-process.json"), "utf8")) as object;
    const home = mkdtempSync(join(tmpdir(), "areneon-native-run-unit-"));
    dirs.push(home);
    const python = join(home, "python");
    writeFileSync(python, `#!/bin/sh\ncat <<'END'\n${JSON.stringify(environment)}\nEND\n`, { mode: 0o755 });
    const base = wave(withBackend, home);
    const standing = resumeStanding(base.state as never);
    const orderOf = (config: typeof withBackend) => ownNativeOrder({
      options: { engine, config, generation: 1, policy_id: base.policy_id, client, pool: base.pool }, standing, backend: { backend_commit: battleBackendOf(withBackend)?.backend_commit } as never, forms: { forms: [] } as never,
      attempt: 1, pair: { of_generation: 0, preview: PAIR.preview, battle: PAIR.battle }, code_commit: execFileSync("git", ["-C", root("."), "rev-parse", "HEAD"], { encoding: "utf8" }).trim(),
      route: () => new Set(), entities: () => [],
    });
    const mine = await orderOf(withBackend);
    const ask = async (name: string, kind: "native" | "showdown", context: object = base, { play, ...own } = mine): Promise<{ order: ShareOrder; found: ReturnType<ReturnType<typeof localExchange>["finished"]>; ran: unknown }> => {
      const { native_games: _none, ...native } = play;
      const order = { schema_version: 1, data_class: "synthetic", ...own, shares: 2, play: kind === "showdown" ? { kind } : { ...native, audit: { kind: "full" }, shadow_games: [] } } as ShareOrder;
      const exchange = join(home, name);
      const out = join(home, `${name}-out`);
      const unit = { exchange, order, share: 1, n: 0, standing: kind === "showdown" ? { ...standing, mode: "showdown" } : standing, worker_python: python, refused_games: join(exchange, "refused-games") };
      const ran = await nativeRunnerWith({ audit: auditPort(), wave_host: () => ({ ...fakeHost(), environment: () => environment }) })({ ...base, ...context, out, state: { unit, last_committed: 0, writers: 1 } } as never);
      return { order, found: localExchange(exchange).finished(order), ran };
    };
    const showdown = await ask("showdown", "showdown", { native_wave: undefined });
    expect(showdown.ran).toEqual({ training_set_hash: "", examples: 0, summary: {} });
    expect([...showdown.found.keys()]).toEqual([1]);
    expect(showdown.found.get(1)?.manifest).toMatchObject({ play: { kind: "showdown" }, games: { played: [1, 3, 5] } });
    // A config that names a native probe changes nothing here: the share on Showdown asks the pinned one.
    const probe = { kind: "probe-native", backend_format: 1, backend_commit: "0".repeat(40), admission_hash: "0".repeat(64) };
    const named = { ...withBackend, generation: { ...withBackend.generation, backends: [...(withBackend.generation.backends ?? []), probe] } } as unknown as typeof withBackend;
    const beside = await ask("beside-a-probe", "showdown", { native_wave: undefined, config: named }, await orderOf(named));
    expect(beside.found.get(1)?.manifest).toMatchObject({ play: { kind: "showdown" }, games: { played: [1, 3, 5] } });
    // No game of the share is played natively, so the host wrote nothing down: it is asked.
    const native = await ask("native", "native");
    expect(native.found.get(1)?.manifest).toMatchObject({ play: { kind: "native", audit: { checked: 0 } }, environment: { r_inv: { queries: expect.any(Number) } } });
    await expect(ask("refused", "native", { native_wave: undefined })).rejects.toThrow("a play unit plays its native shares with --native-wave");
  }, 300_000);

  it("asks a service that was lost in play for no reload: the run goes on without it", async () => {
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, fileURLToPath(new URL("./support/fake-run-ring-service.ts", import.meta.url))]));
    vi.stubEnv("MODE", "die-at-2");
    const host = defaultRunHost(2, { run_dir: "/r" });
    const ids = { preview: "a".repeat(64), battle: "b".repeat(64) };
    await host.begin({ generation: 1, ...ids });
    const { handle } = await host.begin({ generation: 2, ...ids });
    const ask = async (): Promise<void> => {
      for await (const _ of (handle as { play(r: unknown): AsyncIterable<unknown> }).play(requestOf([selfEntry(0, { p1: 0, p2: 1 }), selfEntry(1, { p1: 1, p2: 0 })], undefined, 2))) void _;
    };
    await expect(ask()).rejects.toThrow(/the inference service/);
    const next = await host.begin({ generation: 3, ...ids });
    expect(next).toEqual({ handle });
    expect(() => host.check?.()).not.toThrow(); // the run knows that it is gone
    await expect(ask()).rejects.toThrow(/the inference service/);
    await host.close();
    const other = defaultRunHost(2, { run_dir: "/r" });
    await other.begin({ generation: 1, ...ids });
    expect(() => other.check?.()).not.toThrow();
    await other.close();
    expect(() => other.check?.()).toThrow("closed");
  }, 60_000);

  it("leaves the games of a generation to the play units, and plays none itself", async () => {
    stub();
    const asked: UnitsGeneration[] = [];
    const base = wave(withBackend, mkdtempSync(join(tmpdir(), "areneon-native-run-units-")));
    dirs.push(base.out);
    const handle = { generation: (play: UnitsGeneration) => (asked.push(play), { shares: 2, pair: play.pair, code_commit: play.code_commit, failures: () => Promise.resolve([]), order: () => Promise.reject(new Error("the order arrived")) }) };
    const early = { handle, cancel: () => Promise.resolve() };
    await expect(nativeRunnerWith({ audit: auditPort() })({ ...base, native_wave: { workers: 2, units: 2 }, early } as never)).rejects.toThrow("the order arrived");
    expect(asked).toMatchObject([{ generation: 1, out: base.out, pair: { of_generation: 0, preview: PAIR.preview, battle: PAIR.battle }, state: { last_committed: 0 } }]);
  }, 120_000);

  it("starts the play units with a device, a part of the threads and the processors each", async () => {
    const commands: string[][] = [];
    const run = { run_dir: "/r", worker_python: "python3", unit_command: (kind: string, threads: number) => (commands.push([kind, String(threads)]), ["/nonexistent/program"]) };
    const order = { generation: 1, attempt: 1, shares: 1, play: { kind: "native" } } as ShareOrder;
    const lose = async (host: PlayUnits, writers?: number): Promise<void> => {
      const out = mkdtempSync(join(tmpdir(), "areneon-native-run-units-"));
      dirs.push(out);
      const play = { generation: 1, out, pair: { of_generation: 0, ...PAIR }, policy_id: "p", routed_policy_id: "r", code_commit: "c", state: { last_committed: 0, writers } };
      await expect(host.generation(play).collect(order, {} as never)).rejects.toThrow("lost 5 times");
    };
    const factory = nativeRunnerWith({}).run_host as NonNullable<ReturnType<typeof nativeRunnerWith>["run_host"]>;
    await lose(factory({ workers: 2, units: 2, unit_threads: 60 }, run as never) as PlayUnits);
    // A part that is too small for the writers and the routed processes is made as large as they need.
    await lose(unitsHost({ workers: 2, units: 16, routed: 2 }, run as never, {}, []), 4);
    expect(commands.map(([kind]) => kind)).toEqual(Array.from({ length: 10 }, () => "native"));
    expect(commands[0]?.[1]).toBe("30");
    expect(threadBudget({ writers: 4, routed: 2, total: Number(commands[5]?.[1]) }).rust).toBe(1);
  }, 120_000);

  it("gives every unit its own device of those the run may use", () => {
    expect(unitDevices(2, {})).toEqual(["0", "1"]);
    expect(unitDevices(2, { CUDA_VISIBLE_DEVICES: "" })).toEqual(["", ""]);
    expect(unitDevices(2, { CUDA_VISIBLE_DEVICES: "3, GPU-ab,5" })).toEqual(["3", "GPU-ab"]);
    expect(() => unitDevices(2, { CUDA_VISIBLE_DEVICES: "3" })).toThrow("fewer devices than the run has play units");
  });

  it("names the host command it needs, and refuses one that is not a JSON list of strings", async () => {
    stub();
    vi.stubEnv("ARENEON_AUDIT_COMMAND", JSON.stringify(["audit-digest"]));
    vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", "");
    await expect(nativeGenerationRunner(wave(withBackend, "x"))).rejects.toThrow("ARENEON_WAVE_HOST_COMMAND");
    vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", "not json");
    await expect(nativeGenerationRunner(wave(withBackend, "x"))).rejects.toThrow(/JSON list/);
    vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", "[]");
    await expect(nativeGenerationRunner(wave(withBackend, "x"))).rejects.toThrow(/JSON list/);
    vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", "[1]");
    await expect(nativeGenerationRunner(wave(withBackend, "x"))).rejects.toThrow(/JSON list/);
  });

  it("with workers (--native-workers) starts the service of ARENEON_WAVE_SERVICE_COMMAND with that many workers, and names the command it needs", async () => {
    const script = fileURLToPath(new URL("./support/fake-ring-service.ts", import.meta.url));
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", "");
    expect(() => defaultWaveHost(2, PAIR)).toThrow("ARENEON_WAVE_SERVICE_COMMAND names the inference service program");
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", "[1]");
    expect(() => defaultWaveHost(2, PAIR)).toThrow(/ARENEON_WAVE_SERVICE_COMMAND is a JSON list/);
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script]));
    vi.stubEnv("MODE", "ok");
    const host = defaultWaveHost(2, PAIR);
    const kinds: string[] = [];
    for await (const event of host.play(requestOf([selfEntry(0, { p1: 0, p2: 1 }), selfEntry(1, { p1: 1, p2: 0 })], undefined, 2))) kinds.push(event.kind);
    expect(kinds).toEqual(["record", "record", "done"]);
    await host.close();
  });

  it("offers a run-lifetime host from the service command, unless the caller injected its own wave host", async () => {
    const script = fileURLToPath(new URL("./support/fake-run-ring-service.ts", import.meta.url));
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", "");
    expect(() => defaultRunHost(2, { run_dir: "/r" })).toThrow("ARENEON_WAVE_SERVICE_COMMAND names the inference service program");
    expect(nativeRunnerWith({ wave_host: () => scriptedHost([]) as never }).run_host).toBeUndefined();
    for (const fixed of [["--preview", "a"], ["--battle=b"], ["--seeded-config", "c.json"]]) {
      vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script, ...fixed]));
      expect(() => defaultRunHost(2, { run_dir: "/r" })).toThrow(new RegExp(`gives ${(fixed[0] as string).split("=")[0]}: the run's service`));
    }
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script]));
    vi.stubEnv("MODE", "ok");
    const made: string[] = [];
    const runner = nativeRunnerWith({ run_host: (workers, run) => (made.push(`${workers} ${run.run_dir}`), defaultRunHost(workers, run)) });
    const host = (runner.run_host as NonNullable<typeof runner.run_host>)({ workers: 2 }, { run_dir: "/r" });
    expect(made).toEqual(["2 /r"]);
    const ids = { preview: "a".repeat(64), battle: "b".repeat(64) };
    host.warm?.(ids);
    const began = await host.begin({ generation: 1, ...ids });
    expect(began.served?.preview).toMatch(/^[0-9a-f]{64}$/);
    const kinds: string[] = [];
    for await (const event of (began.handle as { play(r: unknown): AsyncIterable<{ kind: string }> }).play(requestOf([selfEntry(0, { p1: 0, p2: 1 }), selfEntry(1, { p1: 1, p2: 0 })], undefined, 2))) kinds.push(event.kind);
    expect(kinds).toEqual(["record", "record", "done"]);
    await host.close();
    expect(nativeRunnerWith().run_host).toBeTypeOf("function");
  });

  it("starts the host program of a valid command list with its arguments, and closes a host the runner could not use", async () => {
    const script = fileURLToPath(new URL("./support/fake-wave-process.ts", import.meta.url));
    vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", JSON.stringify([process.execPath, script]));
    vi.stubEnv("MODE", "ok");
    const host = defaultWaveHost(undefined, PAIR);
    const entries = [selfEntry(0, { p1: 0, p2: 1 })];
    const kinds: string[] = [];
    for await (const event of host.play(requestOf(entries, undefined, 1))) kinds.push(event.kind);
    expect(kinds).toEqual(["record", "done"]);
    await host.close();
    stub();
    vi.stubEnv("ARENEON_AUDIT_COMMAND", JSON.stringify(["audit-digest"]));
    // A missing forced-mode server variable fails before the first game, and the host the runner started is closed.
    stub({ ARENEON_NINJASK_PYTHON: "", ARENEON_NINJASK_PYTHONPATH: "", ARENEON_NINJASK_DATA: "" });
    const unused = fakeHost();
    await expect(nativeRunnerWith({ audit: auditPort(), wave_host: () => unused })(wave(withBackend, "x"))).rejects.toThrow(/ARENEON_NINJASK_PYTHON/);
    expect(unused.closed).toBe(1);
  });

  it("plays a generation through the wave backend and puts the thread budget and the counters in the summary", async () => {
    stub();
    const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-run-"));
    dirs.push(out);
    const host = fakeHost();
    const ran = await nativeRunnerWith({ audit: auditPort(), wave_host: () => host })(wave(withBackend, out, { routed: 2 }));
    expect(ran.examples).toBeGreaterThan(0);
    const summary = ran.summary as { committed_attempt: number; wave: { routed_processes: number; threads: { rust: number; routed_cores: number }; stats: { play_wall_ms: number } } };
    expect(summary.committed_attempt).toBe(1);
    expect(summary.wave.routed_processes).toBe(2);
    expect(summary.wave.threads).toMatchObject({ rust: 24 - 2 - 2 - 3, routed_cores: 3 });
    expect(host.closed).toBe(1);
  });

  it("hands the wave generation the batch-1 worker for its re-score, and starts it only when a policy decision was played", async () => {
    stub();
    const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-rescore-"));
    dirs.push(out);
    const made: number[] = [];
    const batch1 = () => (made.push(1), idleBatch1());
    const ran = await nativeRunnerWith({ audit: auditPort(), wave_host: () => fakeHost() })({ ...wave(withBackend, out, { routed: 2 }), batch1 } as never);
    expect(ran.examples).toBeGreaterThan(0);
    expect((ran.summary as { rescore: unknown }).rescore).toBeNull();
    expect(made).toEqual([]);
  });

  it("plays on the host that was started early and ends it, and ends it too when the run is refused", async () => {
    stub();
    const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-early-"));
    dirs.push(out);
    const host = fakeHost();
    const cancelled: number[] = [];
    const early = { handle: host, cancel: () => (cancelled.push(1), Promise.resolve()) };
    const ran = await nativeRunnerWith({ audit: auditPort() })({ ...wave(withBackend, out, { routed: 2, workers: 2 }), early });
    expect(ran.examples).toBeGreaterThan(0);
    expect(host.closed).toBe(1);
    expect(cancelled).toEqual([1]);
    const refused = { ...withBackend, generation: { ...withBackend.generation, search_labels: {} } } as never;
    await expect(nativeRunnerWith({ audit: auditPort() })({ ...wave(refused, "x", { workers: 2 }), early })).rejects.toThrow(/generation.search_labels is refused/);
    expect(cancelled).toEqual([1, 1]);
  });

  describe("the service started beside the pool read", () => {
    const script = fileURLToPath(new URL("./support/fake-ring-service.ts", import.meta.url));
    const launches = (log: string): string[][] => (existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").filter((line) => line !== "").map((line) => JSON.parse(line) as string[]) : []);
    const logOf = (): string => {
      const dir = mkdtempSync(join(tmpdir(), "areneon-early-start-"));
      dirs.push(dir);
      return join(dir, "argv.jsonl");
    };

    it("starts nothing for an injected host, the in-process host or a command that cannot be read", () => {
      vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", "");
      const runner = nativeRunnerWith();
      expect(runner.start?.({ workers: 2 }, PAIR)).toBeUndefined();
      expect(runner.start?.({}, PAIR)).toBeUndefined();
      expect(nativeRunnerWith({ wave_host: () => fakeHost() }).start?.({ workers: 2 }, PAIR)).toBeUndefined();
    });

    it("starts the service of the default command at once, and ends it when it is cancelled", async () => {
      const log = logOf();
      vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script]));
      vi.stubEnv("ARGV_LOG", log);
      vi.stubEnv("MODE", "service-hang");
      const started = nativeRunnerWith().start?.({ workers: 2 }, PAIR);
      expect(started).toBeDefined();
      await vi.waitFor(() => expect(launches(log).length).toBe(1));
      const first = started?.cancel();
      await first;
      expect(started?.cancel()).toBe(first); // ending it again ends nothing more
      await started?.cancel();
    });

    describe("the checkpoints of a host started for one generation", () => {
      const [first, second] = [PAIR, { ...PAIR, preview: "c".repeat(64), battle: "d".repeat(64) }];
      const last = (argv: string[], name: string): string | undefined => (argv.includes(name) ? argv[argv.lastIndexOf(name) + 1] : undefined);
      const servedBy = (log: string) => launches(log).map((argv) => ({ run_dir: last(argv, "--run-dir"), preview: last(argv, "--preview"), battle: last(argv, "--battle") }));
      const host = fileURLToPath(new URL("./support/fake-wave-process.ts", import.meta.url));

      it("starts each generation's service with that generation's pair", async () => {
        const log = logOf();
        vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script]));
        vi.stubEnv("ARGV_LOG", log);
        vi.stubEnv("MODE", "service-hang");
        for (const [index, pair] of [first, second].entries()) {
          const started = nativeRunnerWith().start?.({ workers: 1 }, pair);
          await vi.waitFor(() => expect(launches(log)).toHaveLength(index + 1));
          await started?.cancel();
        }
        expect(servedBy(log)).toEqual([first, second]);
      });

      it("starts each generation's in-process host with that generation's pair", async () => {
        const log = logOf();
        vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", JSON.stringify([process.execPath, host]));
        vi.stubEnv("ARGV_LOG", log);
        vi.stubEnv("MODE", "ok");
        for (const pair of [first, second]) {
          const made = defaultWaveHost(undefined, pair);
          for await (const event of made.play(requestOf([selfEntry(0, { p1: 0, p2: 1 })], undefined, 1))) void event;
          await made.close();
        }
        expect(servedBy(log)).toEqual([first, second]);
      });

      it("plays no generation on a host whose command names an earlier generation's pair", async () => {
        stub();
        vi.stubEnv("ARENEON_WAVE_HOST_COMMAND", JSON.stringify([process.execPath, host, "--preview", first.preview, "--battle", first.battle]));
        const play = (pair: typeof first): Promise<unknown> => {
          const out = mkdtempSync(join(tmpdir(), "areneon-host-pair-"));
          dirs.push(out);
          return nativeRunnerWith({ audit: auditPort() })({ ...wave(withBackend, out), pair });
        };
        await expect(play(first)).resolves.toBeDefined();
        await expect(play(second)).rejects.toThrow(/names a --preview checkpoint that is not the generation's/);
      });

      it("refuses a command that names another pair or seeds its own, and takes one that names the generation's", () => {
        for (const [name, workers] of [["ARENEON_WAVE_SERVICE_COMMAND", 1], ["ARENEON_WAVE_HOST_COMMAND", undefined]] as const) {
          const command = (...args: string[]): void => void vi.stubEnv(name, JSON.stringify([process.execPath, host, ...args]));
          command("--preview", first.preview, "--battle", first.battle);
          expect(() => defaultWaveHost(workers, first)).not.toThrow();
          expect(() => defaultWaveHost(workers, second)).toThrow(new NativeRunError(`${name} names a --preview checkpoint that is not the generation's: leave the checkpoints out of the command`));
          command(`--battle=${first.battle}`);
          expect(() => defaultWaveHost(workers, second)).toThrow(/names a --battle checkpoint/);
          command("--battle");
          expect(() => defaultWaveHost(workers, second)).toThrow(/names a --battle checkpoint/);
          command("--seeded-config", "c.json");
          expect(() => defaultWaveHost(workers, first)).toThrow(/--seeded-config/);
        }
      });
    });

    it("gives the service the default cache unless its command, ARENEON_RINV_CACHE or the environment says otherwise", async () => {
      expect(rinvCacheArguments(["python"], {})).toEqual(["--rinv-cache", DEFAULT_RINV_CACHE]);
      expect(DEFAULT_RINV_CACHE.endsWith(join(".tmp", "rinv-cache"))).toBe(true);
      expect(rinvCacheArguments(["python", "--rinv-cache", "/c"], {})).toEqual([]);
      expect(rinvCacheArguments(["python"], { ARENEON_RINV_CACHE: "/c" })).toEqual([]);
      expect(rinvCacheArguments(["python"], { ARENEON_RINV_CACHE: "" })).toEqual([]);
      const log = logOf();
      vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, script]));
      vi.stubEnv("ARGV_LOG", log);
      vi.stubEnv("MODE", "ok");
      const host = defaultWaveHost(1, PAIR, {});
      for await (const event of host.play(requestOf([selfEntry(0, { p1: 0, p2: 1 })], undefined, 1))) void event;
      await host.close();
      const argv = launches(log)[0] as string[];
      expect(argv.slice(argv.indexOf("--rinv-cache"), argv.indexOf("--rinv-cache") + 2)).toEqual(["--rinv-cache", DEFAULT_RINV_CACHE]);
    });
  });

  it("puts the host's stats and per-stage times in the summary's wave block", () => {
    const budget = threadBudget({ writers: 2, routed: 2 });
    const counters = new WaveCounters();
    expect(waveSummary(budget, counters)).not.toHaveProperty("stages");
    expect(waveSummary(budget, counters)).not.toHaveProperty("host_stats");
    counters.host({ cycles: 7, forwards: 3 }, { engine_ns: 11, reducer_encoder_ns: 22, policy_ns: 33, sampler_ns: 44 });
    counters.host({ cycles: 1 }, { engine_ns: 1, reducer_encoder_ns: 1, policy_ns: 1, sampler_ns: 1 });
    const block = waveSummary(budget, counters) as { host_stats?: unknown; stages?: unknown; threads: unknown };
    expect(block.host_stats).toEqual({ cycles: 8, forwards: 3 });
    expect(block.stages).toEqual({ engine_ns: 12, reducer_encoder_ns: 23, policy_ns: 34, sampler_ns: 45 });
    expect(block.threads).toEqual(budget);
  });

  it("reads the sampling from the run config's play settings", () => {
    const play = (value: unknown) => waveSampling({ generation: { play: value } } as never);
    expect(play(undefined)).toEqual({ mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 });
    expect(play({ temperature_ppm: 700_000, truncation: { kind: "threshold", min_ppm: 5000 } })).toEqual({ mode: "sample", temperature_ppm: 700_000, truncation_min_ppm: 5000 });
  });

  it("--native-threads replaces the Rust share of the budget handed to the host and the summary, and moves no identity", async () => {
    stub();
    const seen: number[] = [];
    const run = async (threads?: number, unit_threads?: number) => {
      const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-run-"));
      dirs.push(out);
      return nativeRunnerWith({ audit: auditPort(), wave_host: (budget) => (seen.push(budget.rust), fakeHost()) })(wave(withBackend, out, { routed: 2, ...(threads === undefined ? {} : { threads }), ...(unit_threads === undefined ? {} : { unit_threads }) }));
    };
    const base = await run();
    const over = await run(5);
    // One of two units on a machine of 24 threads: the same formula over its own 12.
    const half = await run(undefined, 12);
    expect(seen).toEqual([24 - 2 - 2 - 3, 5, 12 - 2 - 2 - 3]);
    expect(half.training_set_hash).toBe(base.training_set_hash);
    await expect(run(undefined, 7)).rejects.toThrow("leave the Rust pool no thread");
    expect((over.summary as { wave: { threads: { rust: number; routed_cores: number } } }).wave.threads).toMatchObject({ rust: 5, routed_cores: 3 });
    expect(over.training_set_hash).toBe(base.training_set_hash);
    expect(over.examples).toBe(base.examples);
    const strip = (summary: unknown): unknown => ({ ...(summary as object), wave: undefined });
    expect(strip(over.summary)).toEqual(strip(base.summary));
  });

  it("budgets 4 routed processes when none is chosen, and a run that is not a wave has no wave record", async () => {
    stub();
    const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-run-"));
    dirs.push(out);
    const ran = await nativeRunnerWith({ audit: auditPort(), wave_host: () => fakeHost() })(wave(withBackend, out));
    expect((ran.summary as { wave: { routed_processes: number } }).wave.routed_processes).toBe(4);
    const plain = mkdtempSync(join(tmpdir(), "areneon-native-wave-run-"));
    dirs.push(plain);
    const other = await nativeGenerationRunner(context(withBackend, plain));
    expect((other.summary as { wave?: unknown }).wave).toBeUndefined();
  });

  describe("the tensor audit of the wave path (ADR-032 section 5.4)", () => {
    const play = async (env: Record<string, string>, ports: Parameters<typeof nativeRunnerWith>[0] = {}, standing: { audit?: string } = {}) => {
      stub();
      Object.entries(env).forEach(([k, v]) => vi.stubEnv(k, v));
      const out = mkdtempSync(join(tmpdir(), "areneon-native-wave-run-"));
      dirs.push(out);
      closes.length = 0;
      const base = wave(withBackend, out, { routed: 2 });
      return nativeRunnerWith({ audit: auditPort(), wave_host: () => fakeHost(), ...ports })({ ...base, state: { ...(base.state as object), ...standing } });
    };

    it("audits the run's own policy seats and no other", () => {
      const seat = auditedSeat("policy:a", "policy:r");
      expect([seat("policy:a"), seat("policy:r"), seat("policy:other"), seat("random-legal@v1")]).toEqual([true, true, false, false]);
      expect(auditedSeat("policy:a")("undefined")).toBe(false);
    });

    it("audits in full by default and closes the digest port", async () => {
      const ran = await play({});
      expect((ran.summary as { tensor_audit: unknown }).tensor_audit).toEqual({ mode: "full", checked: 0, mismatched: 0, ms: 0 });
      expect(closes).toEqual([1]);
    });

    it("audits a sample when the setting names a stride", async () => {
      const ran = await play({ ARENEON_NATIVE_AUDIT: "sampled:3" });
      expect((ran.summary as { tensor_audit: { mode: string } }).tensor_audit.mode).toBe("sampled");
    });

    it("takes the setting of the generation's standing over the environment's", async () => {
      const mode = async (env: Record<string, string>, audit: string): Promise<string> => ((await play(env, {}, { audit })).summary as { tensor_audit: { mode: string } }).tensor_audit.mode;
      expect(await mode({ ARENEON_NATIVE_AUDIT: "full" }, "sampled:13")).toBe("sampled");
      expect(await mode({ ARENEON_NATIVE_AUDIT: "sampled:13" }, "full")).toBe("full");
      await expect(play({}, {}, { audit: "off" })).rejects.toThrow(/audited, full or sampled/);
    });

    it("refuses a run with no audit, before any host is started", async () => {
      const made: unknown[] = [];
      await expect(play({ ARENEON_NATIVE_AUDIT: "off" }, { wave_host: () => (made.push(1), fakeHost()) })).rejects.toThrow(/audited, full or sampled/);
      expect(made).toEqual([]);
    });

    it("names the audit command it needs when no port is given, before any host is started", async () => {
      const made: unknown[] = [];
      stub();
      vi.stubEnv("ARENEON_AUDIT_COMMAND", "");
      await expect(nativeRunnerWith({ wave_host: () => (made.push(1), fakeHost()) })(wave(withBackend, "x"))).rejects.toThrow("ARENEON_AUDIT_COMMAND");
      expect(made).toEqual([]);
    });

    it("closes the digest port when the host cannot be used", async () => {
      await expect(play({ ARENEON_NINJASK_PYTHON: "" })).rejects.toThrow(/ARENEON_NINJASK_PYTHON/);
      expect(closes).toEqual([1]);
    });
  });
});

// The root ledger of a run is read, checked and canonicalised once by the process that plays all of the run's generations; a ledger that differs by one byte is read again in full.
const rootLedger = () => ledgerOf([{ count: 60, entities: entitiesOf(traceNamed("x")) }]);

describe("readRootOnce", () => {
  it("returns the same ledger a fresh read gives, and does not read the same text again", () => {
    forgetRoot();
    const root = rootLedger();
    const reads = readRootOnce.reads;
    const first = readRootOnce(structuredClone(root), root.showdown_commit);
    expect(first).toEqual(readBackendAdmission(structuredClone(root), { showdown_commit: root.showdown_commit }));
    expect(admissionHash(first)).toBe(admissionHash(root));
    const again = readRootOnce(structuredClone(root), root.showdown_commit);
    expect(again).toBe(first);
    expect(readRootOnce.reads).toBe(reads + 1);
  });
  it("hands out a ledger that no caller can change, nor the one that gave its text", () => {
    forgetRoot();
    const root = rootLedger();
    const given = structuredClone(root);
    const first = readRootOnce(given, root.showdown_commit);
    expect(() => first.revoked.push({ id: "x", reason: "tampered" } as never)).toThrow(TypeError);
    expect(() => Object.assign(first.entities[0] as object, { admitted: false })).toThrow(TypeError);
    given.revoked.push({ id: "x", reason: "tampered" } as never);
    expect(readRootOnce(structuredClone(root), root.showdown_commit).revoked).toEqual(root.revoked);
  });
  it("refuses a ledger that differs by a byte or names another pin, with the reader's own error, and keeps nothing of it", () => {
    forgetRoot();
    const root = rootLedger();
    readRootOnce(structuredClone(root), root.showdown_commit);
    const changed = structuredClone(root);
    changed.showdown_commit = "f".repeat(40);
    expect(() => readRootOnce(changed, root.showdown_commit)).toThrow(AdmissionError);
    expect(() => readRootOnce(structuredClone(root), "e".repeat(40))).toThrow(AdmissionError);
    expect(readRootOnce(structuredClone(root), root.showdown_commit)).toEqual(root);
  });
  it("reads again after a restart: a new process holds nothing", () => {
    forgetRoot();
    const root = rootLedger();
    readRootOnce(structuredClone(root), root.showdown_commit);
    const reads = readRootOnce.reads;
    forgetRoot();
    readRootOnce(structuredClone(root), root.showdown_commit);
    expect(readRootOnce.reads).toBe(reads + 1);
  });
});
