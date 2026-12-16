// The divergence tripwire of the native wave path: the sample's size and determinism, and an attempt scored again at batch 1 on the real
// native-generation code (the pinned Showdown stands in for the native engine): a clean run records the counts, a different action voids the attempt.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding } from "@areneon/native-engine-bridge";
import { actorRule, featureSetup, GOLDEN_FORMAT, loadEngine, PolicyHandshakeError, type PolicyClient, PolicyReplyError, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { flipDistancePpm, NativeRescoreError, rescoreAttempt, rescoreKey, rescoreSample, type RescoreWorker } from "../src/native-rescore.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8")) as { generation: Record<string, unknown> };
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
  dir = mkdtempSync(join(tmpdir(), "areneon-native-rescore-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const answer = (query: Parameters<PolicyClient["ask"]>[1]) => {
  const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
  const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
  return { schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never;
};
const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({ beginGame: () => Promise.resolve(), ask: (_battle, query) => Promise.resolve(answer(query)) });

type Mode = "same" | "near" | "far" | "ask-fails" | "start-fails" | "close-fails" | "ask-fails-close-fails";
type Log = { started: number; closed: number; queries: Parameters<PolicyClient["ask"]>[1][] };

/**
 * A batch-1 worker that answers as the play's did, or (`near`) another action while its priors put the played action's interval round the draw, or
 * (`far`) another action while its priors put all the mass on another candidate; or one that fails the way a worker does.
 */
const batch1 = (log: Log, mode: Mode = "same"): (() => RescoreWorker) => () => ({
  start: () => (log.started++, mode === "start-fails" ? Promise.reject(new PolicyHandshakeError("secret handshake words")) : Promise.resolve()),
  close: () => (log.closed++, mode === "close-fails" || mode === "ask-fails-close-fails" ? Promise.reject(new Error("close failed")) : Promise.resolve()),
  ask: (_battle, query) => {
    log.queries.push(query);
    if (mode === "ask-fails" || mode === "ask-fails-close-fails") return Promise.reject(new PolicyReplyError("secret reply words"));
    const found = answer(query) as { choice: string };
    return Promise.resolve(mode === "near" || mode === "far" ? { ...found, choice: `${found.choice} other` } : found) as never;
  },
  evaluate: (_battle, query) => {
    const played = query.candidates.findIndex((c) => c.choice === (answer(query) as { choice: string }).choice);
    const mass = mode === "near" ? played : (played + 1) % query.candidates.length;
    return Promise.resolve({ prior_ppm: query.candidates.map((_, i) => (i === mass ? 1_000_000 : 0)), value_ppm: 0 }) as never;
  },
});
const logOf = (): Log => ({ started: 0, closed: 0, queries: [] });

const standIn = (): NativeBackend => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  return nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
};
const even = (plan: readonly { game: number }[]) => new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game));
const input = (out: string, change: Record<string, unknown> = {}) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  out,
  standing: newStanding(ledger),
  backend: standIn(),
  forms,
  classes,
  writers: 2,
  now: () => 1_800_000_000,
  route: even,
  entities: () => TEAM,
  ...change,
});

describe("the sample of the re-score", () => {
  const refs = (n: number) => Array.from({ length: n }, (_, i) => ({ game: i % 17, player: i % 2 === 0 ? ("p1" as const) : ("p2" as const), request_seq: i }));

  it("is 1% of the decisions, at least 256, and all of them when fewer", () => {
    expect(rescoreSample([], "k", 1)).toEqual([]);
    expect(rescoreSample(refs(10), "k", 1)).toHaveLength(10);
    expect(rescoreSample(refs(256), "k", 1)).toHaveLength(256);
    expect(rescoreSample(refs(300), "k", 1)).toHaveLength(256);
    expect(rescoreSample(refs(25_600), "k", 1)).toHaveLength(256);
    expect(rescoreSample(refs(30_000), "k", 1)).toHaveLength(300);
    expect(rescoreSample(refs(30_001), "k", 1)).toHaveLength(301);
  });

  it("is the same sample for the same run key, generation and decisions, whatever order they are listed in", () => {
    const all = refs(2000);
    const a = rescoreSample(all, "run", 3);
    expect(rescoreSample(all, "run", 3)).toEqual(a);
    const key = (r: { game: number; request_seq: number }): string => `${r.game}/${r.request_seq}`;
    expect(rescoreSample([...all].reverse(), "run", 3).map(key).sort()).toEqual(a.map(key).sort());
  });

  it("keeps the order given for decisions with one key", () => {
    const same = [{ game: 1, player: "p1" as const, request_seq: 2, tag: "a" }, { game: 1, player: "p1" as const, request_seq: 2, tag: "b" }];
    expect(rescoreSample(same, "k", 1).map((r) => r.tag)).toEqual(["a", "b"]);
  });

  it("is another sample under another run key or generation", () => {
    const all = refs(2000);
    const key = (r: { game: number; request_seq: number }): string => `${r.game}/${r.request_seq}`;
    const a = new Set(rescoreSample(all, "run", 3).map(key));
    expect(rescoreSample(all, "other", 3).filter((r) => a.has(key(r))).length).toBeLessThan(a.size);
    expect(rescoreSample(all, "run", 4).filter((r) => a.has(key(r))).length).toBeLessThan(a.size);
    expect(rescoreKey("run", 3, { game: 1, player: "p1", request_seq: 2 })).not.toBe(rescoreKey("run", 3, { game: 1, player: "p2", request_seq: 2 }));
  });
});

describe("the distance of a draw from the played action's interval", () => {
  const draw = (x: number): number => Math.round(x * 9_007_199_254_740_992);
  it("is 0 inside the interval and the gap in ppm outside it, by the sampler's cumulative rule", () => {
    expect(flipDistancePpm([500_000, 500_000], 0, draw(0.25))).toBe(0);
    expect(flipDistancePpm([500_000, 500_000], 0, draw(0.500003))).toBe(3);
    expect(flipDistancePpm([500_000, 500_000], 1, draw(0.499995))).toBe(5);
    expect(flipDistancePpm([500_000, 500_000], 1, draw(0.75))).toBe(0);
    expect(flipDistancePpm([500_000, 500_000], 2, draw(0.5))).toBeNull();
  });

  it("follows the play's temperature and truncation", () => {
    // Cooling sharpens the distribution: the leading candidate's interval grows.
    expect(flipDistancePpm([600_000, 400_000], 0, draw(0.65), 500_000)).toBe(0);
    expect(flipDistancePpm([600_000, 400_000], 0, draw(0.65))).toBe(50_000);
    // Truncation drops the small candidate and renormalises the rest, the first highest always kept.
    expect(flipDistancePpm([900_000, 100_000], 0, draw(0.95), undefined, 200_000)).toBe(0);
    expect(flipDistancePpm([900_000, 100_000], 1, draw(0.95), undefined, 200_000)).toBe(50_000);
  });
});

describe("a generation scored again at batch 1", () => {
  it("records the counts of a clean run, and asks the worker the played decisions with their own draws", async () => {
    const out = join(dir, "clean");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const run = await playNativeGeneration(input(out, { rescore: { worker: batch1(log) } }));
    const seen = run.summary.rescore;
    expect(seen).toMatchObject({ attempt: 1, mismatches: 0 });
    expect(seen?.decisions).toBeGreaterThan(0);
    expect(seen).toMatchObject({ differing: 0, tolerated: 0, max_flip_distance_ppm: 0 });
    expect(seen?.sampled).toBe(Math.min(seen?.decisions as number, Math.max(256, Math.ceil((seen?.decisions as number) / 100))));
    expect(seen?.ms).toBeGreaterThanOrEqual(0);
    expect(log).toMatchObject({ started: 1, closed: 1 });
    expect(log.queries).toHaveLength(seen?.sampled as number);
    expect(log.queries.every((q) => q.sampling.kind === "sample" && Number.isInteger(q.sampling.u) && q.policy_id === POLICY)).toBe(true);
    // The same generation draws the same sample again.
    const again = logOf();
    await playNativeGeneration(input(join(dir, "clean-again"), { rescore: { worker: batch1(again) } }));
    expect(again.queries.map((q) => `${q.identity.request_hash}/${q.sampling.kind === "sample" ? q.sampling.u : ""}`).sort()).toEqual(log.queries.map((q) => `${q.identity.request_hash}/${q.sampling.kind === "sample" ? q.sampling.u : ""}`).sort());
  }, 300_000);

  it("fails the attempt with the typed error when an action differs, and leaves nothing of the attempt", async () => {
    const out = join(dir, "other");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const failure = await playNativeGeneration(input(out, { rescore: { worker: batch1(log, "far") }, max_attempts: 1 })).catch((e: unknown) => e as Error);
    // The generation aborts with the failure of the port as its cause (and its words as its own).
    let error: unknown = failure;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect((failure as Error).message).toMatch(/batch-1 re-score chose another action/);
    expect(error).toBeInstanceOf(NativeRescoreError);
    const typed = error as NativeRescoreError;
    expect(typed.message).toMatch(/batch-1 re-score chose another action than the native play for \d+ of \d+ sampled decisions/);
    expect(typed.seen?.mismatches).toBeGreaterThan(0);
    expect(typed.seen?.mismatches).toBe((typed.seen?.differing as number) - (typed.seen?.tolerated as number));
    expect(log.closed).toBe(1);
    expect(existsSync(join(out, "attempts", "1"))).toBe(false);
  }, 300_000);

  it("tolerates a flip the batch-1 priors' rounding explains, and fails one far from the played action's interval", async () => {
    const out = join(dir, "near");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const run = await playNativeGeneration(input(out, { rescore: { worker: batch1(log, "near") } }));
    const seen = run.summary.rescore;
    expect(seen).toMatchObject({ mismatches: 0, max_flip_distance_ppm: 0 });
    expect(seen?.differing).toBe(seen?.sampled);
    expect(seen?.tolerated).toBe(seen?.sampled);
    const far = await playNativeGeneration(input(join(dir, "far"), { rescore: { worker: batch1(logOf(), "far") }, max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = far;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    // (a decision with one candidate has no other action, so its flip is not far from anything)
    expect((error as NativeRescoreError).seen?.mismatches).toBeGreaterThan(0);
    expect((error as NativeRescoreError).seen?.max_flip_distance_ppm).toBeGreaterThan(0);
  }, 300_000);

  it("carries the run's play truncation in the sampling of each query, as the play's seat does", async () => {
    const out = join(dir, "truncated");
    mkdirSync(out, { recursive: true });
    const truncated = { ...config, generation: { ...config.generation, play: { temperature_ppm: 500_000, truncation: { min_ppm: 50_000 } } } } as typeof config;
    const log = logOf();
    await playNativeGeneration(input(out, { options: { engine, config: truncated, generation: 1, policy_id: POLICY, client: client(), pool }, rescore: { worker: batch1(log) } }));
    expect(log.queries.length).toBeGreaterThan(0);
    expect(log.queries.every((q) => q.sampling.kind === "sample" && q.sampling.temperature_ppm === 500_000 && q.sampling.truncation?.kind === "threshold" && q.sampling.truncation.min_ppm === 50_000)).toBe(true);
  }, 300_000);

  it("voids the attempt, and leaves its files, when the worker cannot start", async () => {
    const out = join(dir, "start-fails");
    mkdirSync(out, { recursive: true });
    const failure = await playNativeGeneration(input(out, { rescore: { worker: batch1(logOf(), "start-fails") }, max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = failure;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect((error as NativeRescoreError).message).toBe("the batch-1 worker could not score the sample (PolicyHandshakeError)");
    expect(existsSync(join(out, "attempts", "1"))).toBe(false);
    expect(existsSync(join(out, "episodes"))).toBe(false);
  }, 300_000);

  it("starts no worker when the generation played no native decision", async () => {
    const out = join(dir, "none");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const run = await playNativeGeneration(input(out, { route: () => new Set<number>(), rescore: { worker: batch1(log) } }));
    expect(run.summary.rescore).toBeNull();
    expect(log).toMatchObject({ started: 0, closed: 0 });
  }, 300_000);

  it("scores nothing without the option, and records null", async () => {
    const out = join(dir, "off");
    mkdirSync(out, { recursive: true });
    expect((await playNativeGeneration(input(out))).summary.rescore).toBeNull();
  }, 300_000);

  it("reads the rows the seat played with, and fails closed when they are missing", async () => {
    const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
    let hash = "";
    try {
      featureSetup(engine, withSet("0".repeat(64)));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const featured = withSet(hash);
    const features = (featureSetup(engine, featured) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const worker = Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    const options = { engine, config: featured, generation: 1, policy_id: POLICY, client: worker, pool, features };
    const log = logOf();
    const out = join(dir, "rows");
    mkdirSync(out, { recursive: true });
    const run = await playNativeGeneration(input(out, { options, rescore: { worker: batch1(log) } }));
    expect(run.summary.rescore?.mismatches).toBe(0);
    expect(log.queries.every((q) => q.candidate_features?.feature_set_hash === hash)).toBe(true);
    // The play's sidecars do not stay in a committed generation: scoring its Episodes needs the rows, so it fails closed, and so does a game the plan does not hold.
    const hashes = readdirSync(join(out, "episodes")).map((name) => name.replace(/\.json$/, ""));
    const written = { games: [{ plan_index: 0, stored: [{ hash: hashes[0] as string, behaviour_policy_id: POLICY }] }], audit: { checked: 0, mismatched: [] } };
    const base = { attempt: 1, generation: 1, run_key: "k", dir: out, engine, pool, policy_id: POLICY, features, written, seeds: new Map([[0, "seed"]]), worker: batch1(logOf()) };
    await expect(rescoreAttempt(base)).rejects.toThrow("the rows a sampled decision was played with are missing");
    await expect(rescoreAttempt({ ...base, seeds: new Map() })).rejects.toThrow("not in the plan");
    // A decision the engine refused is drawn again, so it is not scored; a generation of no game scores nothing and starts no worker.
    const copy = join(dir, "refused");
    mkdirSync(join(copy, "episodes"), { recursive: true });
    let marked = 0;
    for (const name of readdirSync(join(out, "episodes"))) {
      const episode = JSON.parse(readFileSync(join(out, "episodes", name), "utf8")) as { decisions: { refused?: string }[] };
      (episode.decisions[0] as { refused?: string }).refused = "x";
      marked += 1;
      writeFileSync(join(copy, "episodes", name), JSON.stringify(episode));
    }
    const all = { ...base, dir: copy, features: undefined, written: { ...written, games: hashes.map((h, i) => ({ plan_index: i, stored: [{ hash: h, behaviour_policy_id: POLICY }] })) }, seeds: new Map(hashes.map((_, i) => [i, "seed"])) };
    const { features: _f, ...bare } = all;
    const baseline = await rescoreAttempt({ ...bare, dir: out, worker: batch1(logOf()) });
    const full = await rescoreAttempt({ ...bare, worker: batch1(logOf()) });
    const idle = logOf();
    const none = await rescoreAttempt({ ...bare, written: { ...written, games: [] }, worker: batch1(idle) });
    expect(none).toMatchObject({ decisions: 0, sampled: 0, mismatches: 0 });
    expect(idle.started).toBe(0);
    expect(marked).toBeGreaterThan(0);
    expect(full.decisions).toBeLessThan(baseline.decisions);
    // A worker that fails is a typed error of the rule (never its own words), and a worker that cannot close hides nothing.
    for (const mode of ["ask-fails", "start-fails", "ask-fails-close-fails"] as const) {
      const failed = logOf();
      const error = (await rescoreAttempt({ ...bare, dir: out, worker: batch1(failed, mode) }).catch((e: unknown) => e)) as Error;
      expect(error).toBeInstanceOf(NativeRescoreError);
      expect(error.message).toMatch(/^the batch-1 worker could not score the sample \(Policy(Reply|Handshake)Error\)$/);
      expect(failed.closed).toBe(1);
    }
    expect((await rescoreAttempt({ ...bare, dir: out, worker: batch1(logOf(), "close-fails") })).mismatches).toBe(0);
    // Without a feature set no rows are read, and a temperature reaches the query.
    const log2 = logOf();
    const { features: _unused, ...plain } = base;
    const seen = await rescoreAttempt({ ...plain, temperature_ppm: 500_000, worker: batch1(log2), clock: () => 7 });
    expect(seen).toMatchObject({ mismatches: 0, ms: 0 });
    expect(log2.queries.every((q) => q.sampling.kind === "sample" && q.sampling.temperature_ppm === 500_000)).toBe(true);
  }, 300_000);
});
